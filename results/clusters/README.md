# Canonical identity-cluster artifacts

These eight TSVs are the **exact cluster assignments used to produce every Condition-B number in
the paper**. They are the missing input to the reproduction pipeline: without them, the harness
cannot be re-run against the published results, only re-derived — and re-derivation does not give
the same clusters (see *Why regeneration is not sufficient*, below).

Format: `sequence_id<TAB>cluster_id`, one row per record, 2959 rows.
Each file covers exactly the 2959 `sequence_id`s of
`data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv`
(`sha256 2e8d3fc30becfdd0…`). Verify with `shasum -a 256 -c MANIFEST.sha256`.

| Artifact | Backend | τ | Clusters | Largest | Singletons |
|---|---|---|---|---|---|
| `clusters_thr0.4.tsv` | MMseqs2 | 0.4 | 2907 | 6 | 2876 |
| `clusters_thr0.5.tsv` | MMseqs2 | 0.5 | 2908 | 6 | 2877 |
| **`clusters_thr0.6.tsv`** | **MMseqs2** | **0.6** | **2913** | **6** | **2884** | 
| `clusters_thr0.7.tsv` | MMseqs2 | 0.7 | 2919 | 6 | 2892 |
| `clusters_align_thr0.4.tsv` | Biopython global align | 0.4 | 2752 | 10 | 2616 |
| `clusters_align_thr0.5.tsv` | Biopython global align | 0.5 | 2823 | 8 | 2739 |
| `clusters_align_thr0.6.tsv` | Biopython global align | 0.6 | 2863 | 6 | 2807 |
| `clusters_align_thr0.7.tsv` | Biopython global align | 0.7 | 2887 | 6 | 2844 |

`clusters_thr0.6.tsv` (MMseqs2, τ = 0.6) is the headline artifact: it produces the reported
Condition-B figures (RF / physchem: ROC-AUC 0.853, PR-AUC 0.539, MCC 0.479).

## Identity definition

Both backends measure identity as **matches / length of the shorter sequence, under global
alignment, with gaps free**. The threshold alone does not specify a clustering — the denominator
and the gap treatment change which sequences group together, and therefore change the numbers.
Stating the convention is not optional; see `configs/EXTRACTED_PARAMS.md` for the exact MMseqs2
flags (`-k 5 -s 7.5 -c 0.8 --cov-mode 0 --cluster-mode 0`), which are tuned for 5–30 aa peptides.

## Why regeneration is not sufficient

Re-running `harness/build_identity_clusters.py` does **not** reproduce these files. MMseqs2 18-8cc5c
on the same input at τ = 0.6 yields **2918** clusters, not 2913 — a different partition, and
therefore different Condition-B numbers. The clustering is sensitive to the MMseqs2 build, and the
version used for the paper was not recorded.

That is why these artifacts are now **deposited rather than merely hashed**. A checksum of a file
that no longer exists proves nothing.

## Provenance

- **Produced on:** `permea-h100` (x86_64 Linux), during the `p-signal-005-honest-eval` experiment.
- **Recovered:** 2026-07-13, from that machine's working directory — the only place they existed.
  They were never committed and were never included in the v1.0.1 Zenodo deposit.
- **MMseqs2 version:** **not recorded** at generation time. This is a known provenance gap; the
  artifacts themselves are the mitigation.
- **Note on the MMseqs2 backend:** cluster count is nearly flat across τ = 0.4–0.7 (2907 → 2919),
  whereas the alignment backend responds strongly (2752 → 2887). MMseqs2 is comparatively
  insensitive in the short-peptide regime, which is exactly why the alignment backend is carried as
  the reference cross-check.

## Environment for bit-exact reproduction

The published numbers are bit-exact **only** on the platform and library set below. Verified: the
same code on arm64 (Apple Silicon) reproduces ROC-AUC exactly but deviates by ~0.001 on PR-AUC and
MCC, because floating-point ordering differs and the F1-maximising threshold search then selects a
different grid point.

```
platform : x86_64 Linux
python   : 3.10.12
sklearn  : 1.7.2
numpy    : 2.2.6
scipy    : 1.15.3
biopython: 1.87   (dataset regeneration only)
```
