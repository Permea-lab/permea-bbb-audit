#!/usr/bin/env python3
"""
build_identity_clusters.py — produce a cluster assignment TSV (sequence_id<TAB>cluster_id)
for identity-controlled grouped CV. Output is consumed by honest_eval.py.

Three backends (clustering is decoupled from evaluation):
  --method mmseqs   : MMseqs2 easy-cluster at --min-seq-id (STANDARD; cite this for the paper)
  --method align    : biopython global-alignment identity, greedy rep clustering (REFERENCE cross-check)
  --method proxy    : difflib ratio + k-mer prefilter (FAST; v0 only, label as proxy)

Short-peptide note: sequences here are 5-30 aa. MMseqs2 needs sensitive settings for short
seqs (small k, high sensitivity, coverage tuned). Defaults below are chosen for that regime;
verify cluster-size distribution looks sane before trusting downstream numbers.

Examples:
  # standard, for several thresholds
  for thr in 0.4 0.5 0.6 0.7; do
    python build_identity_clusters.py --data DATA.csv --method mmseqs \
        --min-seq-id $thr --out clusters_thr${thr}.tsv
  done

  # reference cross-check at one threshold
  python build_identity_clusters.py --data DATA.csv --method align \
      --min-seq-id 0.6 --out clusters_align_thr0.6.tsv
"""
import argparse, csv, os, subprocess, sys, tempfile, shutil, collections, difflib


def load(path):
    rows = list(csv.DictReader(open(path)))
    return [(r["sequence_id"], r["sequence"]) for r in rows]


def write_tsv(path, id2cluster, order):
    with open(path, "w") as f:
        for sid in order:
            f.write(f"{sid}\t{id2cluster[sid]}\n")
    sizes = collections.Counter(id2cluster.values())
    print(f"[done] {path}: {len(sizes)} clusters | largest={max(sizes.values())} | "
          f"singletons={sum(1 for v in sizes.values() if v==1)}")


# ---------------- MMseqs2 (standard) ----------------
def cluster_mmseqs(seqs, min_seq_id, cov=0.8):
    if not shutil.which("mmseqs"):
        sys.exit("mmseqs not found. Install: `conda install -c bioconda mmseqs2` "
                 "or download a static binary from github.com/soedinglab/MMseqs2.")
    tmp = tempfile.mkdtemp(prefix="mmseqs_")
    try:
        fa = os.path.join(tmp, "in.fasta")
        with open(fa, "w") as f:
            for sid, s in seqs:
                f.write(f">{sid}\n{s}\n")
        out = os.path.join(tmp, "clu")
        # short-peptide-friendly: small k, max sensitivity, coverage cov
        cmd = ["mmseqs", "easy-cluster", fa, out, os.path.join(tmp, "tmp"),
               "--min-seq-id", str(min_seq_id), "-c", str(cov), "--cov-mode", "0",
               "-k", "5", "-s", "7.5", "--cluster-mode", "0", "-v", "1"]
        subprocess.run(cmd, check=True)
        id2cluster = {}
        with open(out + "_cluster.tsv") as f:  # rep<TAB>member
            for line in f:
                rep, mem = line.strip().split("\t")
                id2cluster[mem] = rep
        return id2cluster
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------- alignment identity (reference) ----------------
def cluster_align(seqs, min_seq_id, k=3):
    try:
        from Bio.Align import PairwiseAligner
    except ImportError:
        sys.exit("biopython not installed. `pip install biopython` (H100 venv has it).")
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1; aligner.mismatch_score = 0
    aligner.open_gap_score = -1; aligner.extend_gap_score = -1

    def identity(a, b):
        score = aligner.score(a, b)            # number of matches under this scoring
        return score / min(len(a), len(b))     # global identity over shorter peptide

    def kmers(s):
        return {s[i:i+k] for i in range(len(s)-k+1)} if len(s) >= k else {s}

    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][1]))
    reps = []                       # (row_index, kmerset)
    kmer_index = collections.defaultdict(list)
    id2cluster = {}
    for i in order:
        sid, s = seqs[i]; ks = kmers(s)
        cand = set()
        for km in ks:
            cand.update(kmer_index[km])
        best, best_sim = None, 0.0
        for rj in cand:
            sim = identity(s, seqs[reps[rj][0]][1])
            if sim > best_sim:
                best_sim, best = sim, rj
        if best is not None and best_sim >= min_seq_id:
            id2cluster[sid] = seqs[reps[best][0]][0]
        else:
            rj = len(reps); reps.append((i, ks))
            for km in ks:
                kmer_index[km].append(rj)
            id2cluster[sid] = sid
    return id2cluster


# ---------------- difflib proxy (fast, v0 only) ----------------
def cluster_proxy(seqs, thr, k=3):
    def kmers(s):
        return {s[i:i+k] for i in range(len(s)-k+1)} if len(s) >= k else {s}
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][1]))
    reps = []; kmer_index = collections.defaultdict(list); id2cluster = {}
    for i in order:
        sid, s = seqs[i]; ks = kmers(s)
        cand = set()
        for km in ks:
            cand.update(kmer_index[km])
        best, best_sim = None, 0.0
        for rj in cand:
            sim = difflib.SequenceMatcher(None, s, seqs[reps[rj][0]][1]).ratio()
            if sim > best_sim:
                best_sim, best = sim, rj
        if best is not None and best_sim >= thr:
            id2cluster[sid] = seqs[reps[best][0]][0]
        else:
            rj = len(reps); reps.append((i, ks))
            for km in ks:
                kmer_index[km].append(rj)
            id2cluster[sid] = sid
    return id2cluster


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, choices=["mmseqs", "align", "proxy"])
    ap.add_argument("--min-seq-id", type=float, required=True)
    ap.add_argument("--cov", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seqs = load(args.data)
    order = [sid for sid, _ in seqs]
    if args.method == "mmseqs":
        id2c = cluster_mmseqs(seqs, args.min_seq_id, args.cov)
    elif args.method == "align":
        id2c = cluster_align(seqs, args.min_seq_id)
    else:
        id2c = cluster_proxy(seqs, args.min_seq_id)
    write_tsv(args.out, id2c, order)


if __name__ == "__main__":
    main()
