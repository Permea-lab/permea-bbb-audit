# Dataset regeneration & provenance

The benchmark surface is **B3Pred Dataset_3** (2,959 peptides: 269 positive, 2,690 negative).
No row-level sequences are committed to this repository — only the regeneration script and a
checksum/tolerance-verification path.

## Files

| File | Role |
|------|------|
| `regenerate.py` | Rebuilds the dataset from public sources; `--verify` tolerance-checks it against the canonical. |
| `manifest.sha256` | SHA-256 of the canonical file (byte-level identity anchor for the Zenodo asset). |
| `requirements.txt` | Pinned deps for a verified rebuild (`biopython==1.87`). |
| `raw/` | **git-ignored.** Holds the downloaded FASTA, the canonical CSV, and the regenerated CSV — all contain sequences and are never committed. |

## Reproducibility model: scientifically identical (tolerance-verified), not byte-identical

The canonical `legacy_bbb_dataset_with_features_rerun_ready.csv` is a **legacy import**: it was
produced by an earlier analysis pipeline (`compute_features.py`) whose code has since been
**lost**. As a result, its exact byte-for-byte SHA-256 **cannot be reproduced** — the three
float-computed features (`gravy`, `pI`, `aromaticity`) carry last-bit (1-ULP, ~1e-15) float
values that depend on the exact Python/NumPy stack (and, for `gravy`, on a lost accumulation).

What `regenerate.py` **does** reproduce, verified against the canonical:

- **EXACT** on `sequence_id`, `sequence`, `label`, `length`, `charge` (all 2,959 rows)
- **within 1e-9** on `gravy`, `pI`, `aromaticity` (measured max |Δ|: gravy 4.4e-16, pI 1.8e-15,
  aromaticity 9.7e-17)

A <1e-9 shift in these features leaves every downstream analysis result unchanged, so the
regenerated table is **scientifically identical** to the canonical. The canonical file itself is
a **local verification anchor** and remains the byte-level ground truth / identity anchor.

- The canonical CSV is **not separately deposited or re-hosted** (aggregate-only policy). It is
  identified only by its SHA-256 in `manifest.sha256`, and a scientifically identical copy is
  regenerated from the source FASTAs by `regenerate.py`.

## How to reproduce

```bash
pip install -r data/requirements.txt          # biopython==1.87, pandas
# Place your held canonical CSV (or a regenerated copy) into data/raw/ for --verify, then:
python data/regenerate.py --verify
# -> [verify] PASS — scientifically identical to canonical
```

`regenerate.py` fetches the two source FASTA files into `data/raw/` if absent.

Permanent, citable source of these sequences — **B3Pred Dataset_3 source FASTAs (machine-readable
mirror)**, Zenodo concept DOI [`10.5281/zenodo.21364256`](https://doi.org/10.5281/zenodo.21364256)
(always resolves to the latest version).

The same sequences also live at the original B3Pred web server (mutable, not archival):

- positives (269): `https://webs.iiitd.edu.in/raghava/b3pred/Datasets/Positive_B3PPs.fasta`
- negatives (2,690): `https://webs.iiitd.edu.in/raghava/b3pred/Datasets/Negative_Random.fasta`

These were confirmed **content- and order-identical** to the canonical positives/negatives, so
`sequence`, `sequence_id`, and `label` reproduce exactly. Row order = positives (file order) then
negatives (file order).

## Feature spec (recovered from legacy provenance)

- `length` = `float(len(sequence))`
- `charge` = `count(K) + count(R) − count(D) − count(E)` (H excluded)
- `gravy`, `pI`, `aromaticity` via `Bio.SeqUtils.ProtParam.ProteinAnalysis` (Biopython **1.87**)

The canonical additionally carries a constant operational column `source = "legacy_bbb_import"`
(unused by the harness); `regenerate.py` omits it.

## Provenance & honesty notes

- Source: B3Pred (Kumar et al. 2021, doi:10.3390/pharmaceutics13081237). Permanent machine-readable
  archive of the source FASTAs: Zenodo concept DOI
  [`10.5281/zenodo.21364256`](https://doi.org/10.5281/zenodo.21364256) (always resolves to the latest
  version). Original upstream `https://webs.iiitd.edu.in/raghava/b3pred/` is mutable and not archival;
  the authors' Zenodo record `10.5281/zenodo.20093418` is PDF-only (no machine-readable sequences).
  Dataset rights/licensing are the original source's; this repo re-hosts **no** curated sequences.
- The original `compute_features.py` (which produced the canonical) is lost; byte-identical SHA
  reproduction is therefore impossible and is not claimed. This is documented transparently rather
  than papered over.
