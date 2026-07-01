#!/usr/bin/env bash
set -euo pipefail
# 1. regenerate dataset from public sources
# python data/regenerate.py
# 2. verify canonical SHA-256 (abort if mismatch)
# sha256sum -c data/manifest.sha256
# 3. download/regenerate ESM-2 embedding cache (from Zenodo asset or embed script) — NOT in repo
# 4. run evaluation harness (Condition A/B, cluster-bootstrap CIs, permutation, FDR, enrichment)
# python harness/run_all.py --config configs/primary.yaml --out results/
# 4b. cross-dataset overlap (§5.4): regenerate the two public positive sets into data/raw/
#     (Brainpeps + B3Pred positives; NOT shipped), then recompute + verify aggregate fractions
#     against the canonical results/brainpeps_b3pred_overlap.csv (rebuild-then-verify):
# python harness/cross_dataset_overlap.py --b3pred data/raw/b3pred_pos.fasta \
#     --brainpeps data/raw/brainpeps_pos.fasta --out results/brainpeps_b3pred_overlap.csv --verify
# 5. build figures
# python figures/make_figures.py --results results/ --out figures/
echo "Permea BBB audit — reproduction pipeline (scaffold; steps to be wired after harness port)"
