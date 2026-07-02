# Extracted Evaluation Parameters

The evaluation harness (`harness/`) carries no separate config files — all
hyperparameters are hard-coded in the Python modules or passed as flags by the
`run_*.sh` / `c2_*.sh` orchestration scripts. This file documents the actual
values in effect, transcribed verbatim from the source documented from the internal experiment record
(`an-internal-gpu-host:.`, reference values).
It is the input to the manuscript supplement.

Source of truth for each value is cited as `file:line`.

---

## 1. Core honest-eval engine (`honest_eval.py`)

Condition A = random/stratified CV; Condition B = identity-controlled grouped CV.
Delta = B − A at a fixed operating point, with paired cluster-bootstrap 95% CI.

### Models (`make_models()`, honest_eval.py:45–49)
| name | estimator | key params |
|------|-----------|------------|
| `dummy`  | `DummyClassifier` | `strategy="most_frequent"` |
| `logreg` | `LogisticRegression` | `max_iter=2000`, `class_weight="balanced"`; features standardized (`StandardScaler`) |
| `rf`     | `RandomForestClassifier` | `n_estimators=400`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`; no scaling |

The `rf` factory (400 trees / balanced / seed 42) is the "headline / model-matched"
model reused by every downstream script (fdr_family, composition_rf_condB,
permutation_gap_control, matched_negative_probe, nonsingleton_contribution).

### Cross-validation
- Folds **k = 5** (default `--k 5`, honest_eval.py:139).
- Seeds **5** by default (`--seeds 5`); seed list is `range(seeds)` → `[0,1,2,3,4]` (honest_eval.py:138, 146).
  - Condition A splitter: `StratifiedKFold(k, shuffle=True, random_state=s)` (honest_eval.py:83).
  - Condition B splitter: `StratifiedGroupKFold(k, shuffle=True, random_state=s)`, groups = clusters (honest_eval.py:84).
- Extra-seed stability run uses **`--seeds 20`** (run_p006_trackB.sh:36, "B3").

### Operating point / threshold tuning (`tune_threshold`, honest_eval.py:61–64)
- Threshold chosen to **maximize F1** over grid `np.linspace(0.05, 0.95, 19)` (i.e. 0.05, 0.10, …, 0.95).
- Falls back to 0.5 when scores are degenerate (≤1 unique value).

### Metrics (honest_eval.py:15–18)
- Rank metrics: `roc_auc`, `pr_auc`.
- Threshold metrics: `mcc`, `f1`, `balanced_acc`, `precision`, `recall`.
- Physchem feature columns: `length, charge, gravy, pI, aromaticity` (honest_eval.py:15).

### Paired bootstrap CI (`paired_bootstrap` / `make_cluster_resampler`, honest_eval.py:93–122)
- **n_boot = 2000** (default `--n-boot 2000`, honest_eval.py:140); `--n-boot 0` skips CI (point-estimate-only pass).
- Bootstrap RNG **seed = 0** (`np.random.default_rng(0)`, honest_eval.py:110, 155).
- Resampling unit = **cluster** (resamples whole clusters with replacement) under Condition B; row-level fallback when no groups.
- CI = percentile **[2.5, 97.5]** of the resampled Δ distribution; `ci_excludes_zero` = (lo>0 or hi<0).

---

## 2. Identity clustering (`build_identity_clusters.py`)

Cluster assignment TSVs (per-sequence → cluster id) consumed by grouped CV.
NOTE: the TSV outputs themselves are row-level (per-sequence) and were **not** ported.

### Thresholds τ (min-seq-id)
- Full sweep generated: **τ ∈ {0.4, 0.5, 0.6, 0.7}** (docstring example, build_identity_clusters.py:17).
- **Manuscript primary threshold: τ = 0.6** (permutation_gap_control.py:27; used as default `clusters_thr0.6` throughout).

### MMseqs2 backend (`cluster_mmseqs`, standard/headline, build_identity_clusters.py:44–67)
`mmseqs easy-cluster` with short-peptide-friendly settings (sequences are 5–30 aa):
`--min-seq-id <τ>  -c 0.8  --cov-mode 0  -k 5  -s 7.5  --cluster-mode 0  -v 1`
- coverage `cov = 0.8` (default `--cov 0.8`, build_identity_clusters.py:143).

### Alignment backend (`cluster_align`, reference cross-check, build_identity_clusters.py:71–109)
Biopython `PairwiseAligner`, global mode: `match_score=1, mismatch_score=0,
open_gap_score=-1, extend_gap_score=-1`; identity = matches / len(shorter peptide);
greedy representative clustering with k-mer prefilter `k = 3`.

### Proxy backend (`cluster_proxy`, fast v0 only, build_identity_clusters.py:113–135)
`difflib.SequenceMatcher` ratio, k-mer prefilter `k = 3`. Labeled "proxy"; not for headline numbers.

---

## 3. Downstream / robustness scripts

### `permutation_gap_control.py` (§4 — label-permutation on the A−B gap)
- Statistic: gap = PR-AUC(Cond A) − PR-AUC(Cond B), endpoint `pr_auc` (line 28).
- Clustering: **align τ = 0.6** (`results/clusters_align_thr0.6.tsv`, line 27) — manuscript primary.
- Model: `rf` factory (400 trees, balanced, seed 42); **k = 5**; single CV seed.
- `CV_SEED = 0`, `PERM_SEED = 12345` (lines 29–30).
- **n_perm = 200** default (line 53). *(The committed `results/permutation_gap_control.csv` is the n=200 run; the n=1000 run was still executing on the server and was intentionally NOT ported.)*
- p-value: two-sided, `(1 + #{|null gap| ≥ |obs gap|}) / (n_perm + 1)` (line 79).

### `permutation_control.py` (§4 — per-condition negative control)
- Clustering: mmseqs τ = 0.6 (`results/clusters_thr0.6.tsv`, line 16).
- `cv_seed = 0`, **k = 5** (line 34); **n_perm = 200** default (line 42).
- p-value: one-sided `(1 + #{null ≥ observed}) / (n_perm + 1)` (line 70).

### `fdr_family.py` (§5.1 — multiple-comparison control)
- Family: P1 leakage drops (B−A) + P2 ESM-minus-composition residuals.
- Clustering: mmseqs **τ = 0.6** (line 17); model = `rf`; metrics `roc_auc, pr_auc, mcc` (line 21).
- **NBOOT = 2000**, bootstrap seed 0 (line 20); two-sided cluster-bootstrap p = 2·min(P(Δ≤0), P(Δ≥0)).
- **Benjamini-Hochberg FDR at q = 0.05** (`bh_fdr`, line 44, 120).

### `composition_rf_condB.py` (model-matched P2)
- 20-dim AA composition, same `rf` factory (400 trees / balanced / seed 42), Condition B, mmseqs τ = 0.6.
- `SEEDS = [0,1,2,3,4]`, `K = 5`, `NBOOT = 2000` (lines 18–20); metrics `roc_auc, pr_auc, mcc`.
- Cluster file overridable via env `C2_CLU`; output dir via env `C2_PUB` (default `results/a1_p2_clusterboot`).

### `condB_ci.py` (A3 — standalone Condition-B CIs)
- Seed-0 Condition-B OOF, mmseqs **τ = 0.6** (`THR="0.6"`), **NBOOT = 2000** (lines 12–13); metrics ROC-AUC/PR-AUC/MCC.

### `enrichment_condB.py` (C3 — top-k% enrichment under Condition B)
- **TOPK = [0.01, 0.05, 0.10]**, `SEEDS = range(5)`, `K = 5` (lines 23–25); default clusters mmseqs τ = 0.6.

### `confound_probe.py` (P2/P3 construct-validity, CPU only)
- `LogisticRegression(max_iter=2000, class_weight="balanced")` under `StratifiedKFold(5, shuffle=True, random_state=seed)`.
- Seeds **5** default (`--seeds 5`, line 43); seed list `range(seeds)`.

### `matched_negative_probe.py` (B-r2.1)
- `SEEDS = range(5)`, `K = 5` (lines 24–25); `rf` factory under `StratifiedKFold`; matches negatives on length (and length+composition) via nearest-neighbour on standardized features.

### `nonsingleton_contribution.py` (A-r2.1)
- `CLUSTERS = [mmseqs_thr0.6, align_thr0.6]`, `REPS = [physchem, esm2_35m, esm2_150m]`, `SEEDS = range(5)`, `K = 5` (lines 23–29).

### `b3pdb_overlap_arm.py` (§5.4/§5.3)
- Provenance-level overlap arm (no numeric hyperparameters); sequence-level overlap not computable (B3Pdb bulk files 404 + rights-flagged).

---

## 4. Representations / embeddings

Embeddings are generated by `embed_esm2.py` (H100/GPU) as `(N, D)` `.npy` in exact CSV
row order. The `.npy` matrices are **row-level and were NOT ported** (see report). Models used:

| representation | model | file (server, not ported) |
|----------------|-------|----------------------------|
| physchem       | 5 physchem features | (computed inline) |
| composition    | 20-dim AA frequency | `private_embeddings/composition_20d.npy` |
| esm2_35m       | ESM-2 t12 35M  | `esm2_t12_35m.npy` (+ `_max`, `_cls` readouts) |
| esm2_150m      | ESM-2 t30 150M | `esm2_t30_150m.npy` (+ `_max`, `_cls` readouts) |
| esm2_650m      | ESM-2 t33 650M | `esm2_t33_650m.npy` |

Pooling: mean-pool by default; `max` and `cls` alternative readouts generated by `c2_embed.sh` for the 35M/150M model-matched robustness check.

---

## 5. Orchestration (threshold/seed grids actually run)

| script | grid |
|--------|------|
| `run_step5.sh`        | esm2_35m, esm2_150m · align · τ ∈ {0.4, 0.6} · seeds 5 · n_boot 2000 |
| `run_a1_c3.sh`        | physchem/35m/150m · {mmseqs, align} τ=0.6 · seeds 5 · n_boot 2000 · + enrichment C3 |
| `run_p006_trackA.sh`  | physchem {mmseqs,align} + 35m/150m mmseqs · τ ∈ {0.4, 0.6, 0.7} · seeds 5 · n_boot 2000 · + confound probe |
| `run_p006_trackB.sh`  | 650M mmseqs τ ∈ {0.4,0.6,0.7}; seeds=20 stability (τ=0.6, n_boot 0); τ=0.5 fill (n_boot 2000) |
| `c2_embed.sh`         | GPU: generate max/cls readout embeddings (35M, 150M) |
| `c2_eval.sh`          | ESM-minus-composition residual + cluster-bootstrap CI, {mmseqs,align} τ=0.6, seeds 5, n_boot 2000 |
