#!/usr/bin/env python3
"""data/regenerate.py — rebuild the B3Pred Dataset_3 benchmark surface from public
sources, then TOLERANCE-VERIFY it against the canonical release.

Reproducibility model: *scientifically identical (tolerance-verified)*, NOT byte-identical.
------------------------------------------------------------------------------------------
The canonical file ``legacy_bbb_dataset_with_features_rerun_ready.csv`` is a legacy import
whose original feature-computation code has been lost. Its ``gravy`` column carries a
last-bit (1-ULP, <1e-9) float representation from that lost accumulation, which cannot be
byte-reproduced. Every other column, plus the exact sequences and row order, IS reproducible
from the public B3Pred Dataset_3 FASTA with Biopython 1.87. This script reconstructs the
dataset and verifies:

    sequence_id, sequence, label, length, charge  -> EXACT match
    gravy, pI, aromaticity                        -> |Δ| < 1e-9

so the regenerated table is scientifically identical to the canonical (analysis results are
invariant to a <1e-9 shift). The three float-computed features (gravy, pI, aromaticity) can
differ from the canonical at the last floating-point bit (~1e-15) because that depends on the
exact Python/NumPy/BLAS stack that produced the canonical, which is not fully pinned; gravy in
addition carries a lost-code accumulation difference. length and charge are exact integers
stored as floats. The canonical CSV itself is distributed as a Zenodo asset
(Zenodo DOI 10.5281/zenodo.20093418 (MIT License)) and is the byte-level ground truth / identity anchor; its SHA-256 is
recorded in data/manifest.sha256. This script is the open regeneration path, not a bit-for-bit
rebuild of a lost artifact.

Public sources (B3Pred; Kumar et al. 2021, doi:10.3390/pharmaceutics13081237):
    positives (269):  https://webs.iiitd.edu.in/raghava/b3pred/Datasets/Positive_B3PPs.fasta
    negatives (2690): https://webs.iiitd.edu.in/raghava/b3pred/Datasets/Negative_Random.fasta
Row order = positives (file order) then negatives (file order), matching the canonical.

Feature spec (recovered from legacy provenance; verified byte-exact except gravy repr):
    length      = float(len(sequence))
    charge      = count(K) + count(R) - count(D) - count(E)
    gravy, pI, aromaticity  via Bio.SeqUtils.ProtParam.ProteinAnalysis  (biopython==1.87)

Row-level policy: the FASTA inputs, the canonical CSV, and the regenerated CSV all contain
peptide sequences and live ONLY in data/raw/ (git-ignored). Nothing row-level is committed.
"""
from __future__ import annotations
import argparse, os, ssl, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
CANONICAL_NAME = "legacy_bbb_dataset_with_features_rerun_ready.csv"

# Data source (permanent, citable):
#   B3Pred Dataset_3 (Kumar, Patiyal, Dhall, Sharma & Raghava, 2021,
#   Pharmaceutics 13:1237, doi:10.3390/pharmaceutics13081237).
#   Archived under Zenodo DOI 10.5281/zenodo.20093418, MIT License.
#   The webs.iiitd.edu.in FASTA URLs below are the same sequences at the
#   original web server; either source reconstructs an identical benchmark.
SOURCES = {  # label -> (filename in data/raw/, public URL)
    1: ("Positive_B3PPs.fasta", "https://webs.iiitd.edu.in/raghava/b3pred/Datasets/Positive_B3PPs.fasta"),
    0: ("Negative_Random.fasta", "https://webs.iiitd.edu.in/raghava/b3pred/Datasets/Negative_Random.fasta"),
}
COLUMNS = ["sequence_id", "sequence", "label", "length", "charge", "gravy", "pI", "aromaticity"]
EXACT_COLUMNS = ["sequence_id", "sequence", "label", "length", "charge"]
TOL_COLUMNS = ["gravy", "pI", "aromaticity"]
FLOAT_TOL = 1e-9
EXPECTED_BIOPYTHON = "1.87"


def _require_biopython():
    try:
        import Bio
        from Bio.SeqUtils.ProtParam import ProteinAnalysis  # noqa: F401
    except ImportError:
        sys.exit("biopython is required. Install the pinned version:  pip install biopython==1.87")
    if Bio.__version__ != EXPECTED_BIOPYTHON:
        print(f"[warn] biopython {Bio.__version__} != pinned {EXPECTED_BIOPYTHON}; "
              "pI/aromaticity/gravy may differ. Pin biopython==1.87 for verified reproduction.")


def ensure_raw(fname, url):
    """Return path to data/raw/<fname>, downloading from the public source if absent."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, fname)
    if os.path.exists(path):
        return path
    print(f"[fetch] {url}")
    try:
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r:
            data = r.read()
    except ssl.SSLError:
        print("[warn] TLS verification failed for the B3Pred host; retrying without verification.")
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r:
            data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return path


def read_fasta(path):
    """Return normalized (uppercase, alphabetic-only) sequences in file order."""
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur)); cur = []
            elif line:
                cur.append("".join(ch for ch in line.upper() if ch.isalpha()))
    if cur:
        seqs.append("".join(cur))
    return seqs


def features(seq):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    pa = ProteinAnalysis(seq)
    return dict(
        length=float(len(seq)),
        charge=float(seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")),
        gravy=pa.gravy(),
        pI=pa.isoelectric_point(),
        aromaticity=pa.aromaticity(),
    )


def build():
    import pandas as pd
    _require_biopython()
    rows = []
    idx = 0
    for label in (1, 0):  # positives first, then negatives (matches canonical row order)
        fname, url = SOURCES[label]
        for seq in read_fasta(ensure_raw(fname, url)):
            idx += 1
            f = features(seq)
            rows.append(dict(sequence_id=f"legacy_bbb_{idx:06d}", sequence=seq, label=label, **f))
    return pd.DataFrame(rows, columns=COLUMNS)


def verify(regen, canonical_path):
    """Tolerance verification: EXACT on discrete columns; |Δ| < 1e-9 on float features."""
    import pandas as pd
    if not os.path.exists(canonical_path):
        sys.exit(f"[verify] canonical not found: {canonical_path}\n"
                 "Download the canonical CSV (Zenodo asset; Zenodo DOI 10.5281/zenodo.20093418 (MIT License)) into data/raw/.")
    canon = pd.read_csv(canonical_path)
    if len(canon) != len(regen):
        sys.exit(f"[verify] FAIL: row count regen={len(regen)} vs canonical={len(canon)}")

    problems = []
    for col in EXACT_COLUMNS:
        if col not in canon.columns:
            problems.append(f"{col}: missing from canonical"); continue
        ne = (regen[col].reset_index(drop=True) != canon[col].reset_index(drop=True))
        if ne.any():
            i = int(ne.idxmax())
            problems.append(f"{col}: {int(ne.sum())} rows differ (first row {i}: "
                            f"regen={regen[col].iloc[i]!r} canon={canon[col].iloc[i]!r})")

    tol_report = {}
    for col in TOL_COLUMNS:
        if col not in canon.columns:
            problems.append(f"{col}: missing from canonical"); continue
        diff = (regen[col].reset_index(drop=True) - canon[col].reset_index(drop=True)).abs()
        dmax = float(diff.max())
        n_over = int((diff >= FLOAT_TOL).sum())
        tol_report[col] = (dmax, int((diff > 0).sum()))
        if n_over:
            problems.append(f"{col}: {n_over} rows exceed tol {FLOAT_TOL:g} (max |Δ|={dmax:.3e})")

    if problems:
        print("[verify] FAIL — not scientifically identical:")
        for p in problems:
            print("   -", p)
        return False

    print("[verify] PASS — scientifically identical to canonical")
    print(f"   EXACT match: {', '.join(EXACT_COLUMNS)}")
    for col in TOL_COLUMNS:
        dmax, n_repr = tol_report[col]
        print(f"   {col}: within 1e-9 on all {len(regen)} rows "
              f"(max |Δ|={dmax:.3e}; {n_repr} rows differ only in float representation)")
    print("   (canonical additionally carries a constant operational column 'source'="
          "'legacy_bbb_import', not reproduced here)")
    return True


def main():
    ap = argparse.ArgumentParser(description="Regenerate the B3Pred Dataset_3 surface from public sources.")
    ap.add_argument("--out", default=os.path.join(RAW, "legacy_bbb_dataset_regenerated.csv"),
                    help="output CSV path (default: data/raw/, git-ignored — contains sequences)")
    ap.add_argument("--verify", action="store_true", help="tolerance-verify against the canonical CSV")
    ap.add_argument("--canonical", default=os.path.join(RAW, CANONICAL_NAME),
                    help="canonical CSV (Zenodo asset) for --verify")
    args = ap.parse_args()

    df = build()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[done] wrote {args.out}  ({len(df)} rows, {sum(df.label == 1)} pos / {sum(df.label == 0)} neg)")

    if args.verify:
        ok = verify(df, args.canonical)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
