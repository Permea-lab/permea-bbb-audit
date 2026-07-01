#!/usr/bin/env bash
set -euo pipefail
# 1. regenerate dataset from public sources
# python data/regenerate.py
# 2. verify canonical SHA-256 (abort if mismatch)
# sha256sum -c data/manifest.sha256
# 3. download/regenerate ESM-2 embedding cache (from Zenodo asset or embed script) — NOT in repo
# 4. run evaluation harness (Condition A/B, cluster-bootstrap CIs, permutation, FDR, enrichment)
# python harness/run_all.py --config configs/primary.yaml --out results/
# 5. build figures
# python figures/make_figures.py --results results/ --out figures/
echo "Permea BBB audit — reproduction pipeline (scaffold; steps to be wired after harness port)"
