# Reproducibility package — Do Blood–Brain Barrier Peptide Predictors Measure Penetration, or Their Benchmarks? A Construct-Validity Audit

Reproducibility package for the construct-validity audit of blood–brain barrier (BBB) peptide-penetration predictors (Permea Labs, Paper 1).

**This is not a new predictor.** It is an identity-controlled re-evaluation of the standard BBB-peptide benchmark (B3Pred Dataset_3; 2,959 peptides, 269 pos / 2,690 neg), plus a shared-source provenance/overlap map and an open, fixed evaluation harness.

## What this repo lets you do
Clone it and reproduce every aggregate number in the paper — leakage (Condition A vs B), representation-inflation (frozen ESM-2 vs 20-dim composition), assumed-negative probe, cross-dataset overlap, label-permutation control, and Benjamini–Hochberg FDR — on CPU, without any row-level data being redistributed.

## Reproducibility model: rebuild-then-verify
No raw sequences, per-row predictions, or embedding matrices are shipped. Instead:
1. `data/regenerate.py` rebuilds the exact benchmark from documented public sources.
2. `data/manifest.sha256` lets you confirm the rebuilt dataset is scientifically identical to the canonical file (tolerance-verified: sequences/ids/labels/length/charge exact; GRAVY/pI/aromaticity within 1e-9), pinned to canonical SHA-256 `2e8d3fc3…f8abf`.
3. The ESM-2 embedding cache is provided as a separate Zenodo asset (or regenerable via the embed script) — it is not in this repo, to keep it lightweight.

## Quickstart (target: ~3 minutes on CPU)
```
git clone https://github.com/Permea-lab/permea-bbb-audit
cd permea-bbb-audit
bash run.sh
```
(run.sh: regenerate → verify SHA → [fetch embedding cache] → evaluate → figures)

## Layout
- `data/` — regeneration script + checksum manifest (no row-level data)
- `harness/` — evaluation code (Condition A/B, cluster-bootstrap, permutation, FDR, enrichment)
- `configs/` — thresholds, folds, hyperparameters
- `results/` — aggregate metrics + CIs (no row-level)
- `figures/` — figure regeneration
- `supplementary/` — Supplementary Methods & Tables

## Paper & data
- Preprint: bioRxiv — link on posting
- Archived snapshot: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21134112.svg)](https://doi.org/10.5281/zenodo.21134112) (concept DOI, all versions; this release: 10.5281/zenodo.21134113)
- Benchmark data: B3Pred Dataset_3, Zenodo DOI 10.5281/zenodo.20093418 (MIT License; Kumar et al. 2021).
- Datasets are pointed to at their original public sources; nothing curated is re-hosted.

## Citation
See `CITATION.cff`.

## License
Code under MIT (`LICENSE`). Dataset content remains under its original sources' terms; this repo redistributes no curated sequences.
The benchmark sequences originate from B3Pred Dataset_3 (Zenodo 10.5281/zenodo.20093418), released under the MIT License; that dataset is cited, not re-hosted.