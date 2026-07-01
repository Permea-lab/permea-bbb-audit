#!/usr/bin/env python3
"""cross_dataset_overlap.py — §5.4 cross-dataset positive-sequence overlap
(Brainpeps <-> B3Pred), AGGREGATE FRACTIONS ONLY (no sequences emitted).

Purpose / reproducibility model
-------------------------------
The manuscript §5.4 reports that public "independent" BBB peptide datasets share
positive sequences. This script is the reproduction path for those fractions:
it reads two positive-sequence sets from their PUBLIC sources (regenerated into
data/raw/, which is git-ignored and NOT shipped — same rebuild-then-verify model
as data/regenerate.py) and writes results/brainpeps_b3pred_overlap.csv containing
only counts and percentages. No peptide sequences are written or redistributed.

Identity metric (as specified in §5.4): "LCS / shorter, free-gap".
  identity(a, b) = |LCS(a, b)| / min(|a|, |b|)
where LCS is the longest common subsequence (subsequences allow arbitrary gaps at
no penalty => "free-gap"). This is symmetric and normalized by the shorter peptide.
  * exact (verbatim)      : normalized string equality (a == b)
  * near-duplicate (>=0.9): best identity to any comparator sequence >= 0.9
                            (exact matches are a subset of near-duplicates)

Both directions are reported. X -> Y = fraction of X's positives whose best match
in Y is exact / near-duplicate. Denominators are |X| (unique, normalized).

Inputs (regenerate from public sources; neither is committed to this repo):
  --b3pred     FASTA or CSV (column 'sequence') of B3Pred Dataset_3 unique positives
  --brainpeps  FASTA or CSV (column 'sequence') of Brainpeps BBB positives

Verification: the committed results/brainpeps_b3pred_overlap.csv holds the CANONICAL
§5.4 fractions (Brainpeps->B3Pred 54.0 / 82.5 ; B3Pred->Brainpeps 27.9 / 88.3) as the
verification target, analogous to data/manifest.sha256 for the dataset. Run this
script against the regenerated inputs and pass --verify to assert a match (--tol pp).

Claim boundary: aggregate overlap fractions only; computational evaluation; no
sequences redistributed; no wet-lab/transport/clinical claim.
"""
import argparse, csv, json, os, sys

CANONICAL = [
    # direction, denominator_n, comparator_n, exact_verbatim_pct, near_dup_ge0_9_pct
    ("Brainpeps->B3Pred", 137, 265, 54.0, 82.5),
    ("B3Pred->Brainpeps", 265, 137, 27.9, 88.3),
]
IDENTITY_METRIC = "LCS/shorter free-gap"
NEAR_DUP_THRESHOLD = 0.9


def normalize(seq):
    """Uppercase, keep only alphabetic residue characters."""
    return "".join(ch for ch in str(seq).upper() if ch.isalpha())


def read_sequences(path):
    """Read a positive-sequence set from FASTA (>) or CSV (column 'sequence').
    Returns a sorted list of unique, normalized, non-empty sequences."""
    seqs = set()
    with open(path) as f:
        head = f.read(1); f.seek(0)
        if head == ">":                                   # FASTA
            cur = []
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if cur: seqs.add(normalize("".join(cur))); cur = []
                elif line:
                    cur.append(line)
            if cur: seqs.add(normalize("".join(cur)))
        else:                                             # CSV with a 'sequence' column
            rdr = csv.DictReader(f)
            col = "sequence" if "sequence" in (rdr.fieldnames or []) else (rdr.fieldnames or [None])[0]
            for row in rdr:
                seqs.add(normalize(row[col]))
    return sorted(s for s in seqs if s)


def lcs_len(a, b):
    """Longest common subsequence length (free-gap). O(|a|*|b|); peptides are 5-30 aa."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else (prev[j] if prev[j] >= cur[j - 1] else cur[j - 1])
        prev = cur
    return prev[len(b)]


def identity(a, b):
    m = min(len(a), len(b))
    return (lcs_len(a, b) / m) if m else 0.0


def overlap_fractions(X, Y):
    """X -> Y: (exact_pct, near_dup_pct) over |X|. exact = verbatim equality;
    near-dup = best identity to any y in Y >= NEAR_DUP_THRESHOLD (exact included)."""
    Yset = set(Y)
    n = len(X)
    if n == 0:
        return 0.0, 0.0
    exact = near = 0
    for x in X:
        is_exact = x in Yset
        if is_exact:
            exact += 1; near += 1; continue
        if any(identity(x, y) >= NEAR_DUP_THRESHOLD for y in Y):
            near += 1
    return round(100 * exact / n, 1), round(100 * near / n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3pred", help="B3Pred Dataset_3 unique positives (FASTA/CSV)")
    ap.add_argument("--brainpeps", help="Brainpeps BBB positives (FASTA/CSV)")
    ap.add_argument("--out", default="results/brainpeps_b3pred_overlap.csv")
    ap.add_argument("--verify", action="store_true",
                    help="compare computed fractions to the canonical committed CSV and abort on mismatch")
    ap.add_argument("--tol", type=float, default=0.5, help="verify tolerance in percentage points")
    args = ap.parse_args()

    if not (args.b3pred and args.brainpeps):
        sys.exit("Inputs required. Regenerate the two public positive sets into data/raw/ first "
                 "(not shipped; see data/regenerate.py model), then pass --b3pred and --brainpeps. "
                 "The committed results/brainpeps_b3pred_overlap.csv holds the canonical §5.4 target.")

    b3 = read_sequences(args.b3pred)
    bp = read_sequences(args.brainpeps)
    fwd = overlap_fractions(bp, b3)     # Brainpeps -> B3Pred
    rev = overlap_fractions(b3, bp)     # B3Pred -> Brainpeps
    rows = [
        dict(direction="Brainpeps->B3Pred", denominator_n=len(bp), comparator_n=len(b3),
             exact_verbatim_pct=fwd[0], near_dup_ge0_9_pct=fwd[1], identity_metric=IDENTITY_METRIC),
        dict(direction="B3Pred->Brainpeps", denominator_n=len(b3), comparator_n=len(bp),
             exact_verbatim_pct=rev[0], near_dup_ge0_9_pct=rev[1], identity_metric=IDENTITY_METRIC),
    ]
    fields = list(rows[0].keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"[done] wrote {args.out}  (|Brainpeps|={len(bp)}, |B3Pred|={len(b3)})")
    for r in rows:
        print(f"  {r['direction']:>18}: exact {r['exact_verbatim_pct']}%  near-dup>=0.9 {r['near_dup_ge0_9_pct']}%")

    if args.verify:
        bad = []
        for (d, _, _, ex, nd), r in zip(CANONICAL, rows):
            if abs(r["exact_verbatim_pct"] - ex) > args.tol or abs(r["near_dup_ge0_9_pct"] - nd) > args.tol:
                bad.append(f"{d}: got ({r['exact_verbatim_pct']},{r['near_dup_ge0_9_pct']}) vs canonical ({ex},{nd})")
        if bad:
            sys.exit("[verify] MISMATCH beyond tol=%.2fpp:\n  " % args.tol + "\n  ".join(bad))
        print(f"[verify] OK — matches canonical §5.4 within {args.tol}pp")


if __name__ == "__main__":
    main()
