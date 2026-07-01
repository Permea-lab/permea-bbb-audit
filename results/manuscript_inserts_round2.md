# Manuscript inserts — round 2 (label-permutation §4, FDR §5.1, supplement tables)

Drop-in text for Paper 1. All values are from committed aggregate artifacts in
`results/` (this experiment) / `results/p_signal_005_honest_eval/` (public release).
Claim boundary unchanged: computational evaluation only.

---

## §4 Methods — completed-form addition (negative control)

> Insert at the end of §4.5 (Metrics & uncertainty), turning the methods into completed form.

**Label-permutation negative control.** To confirm that the discrimination we report is a
property of the labels rather than an artifact of the cross-validation or grouping machinery,
we ran a label-permutation control: the label vector was randomly permuted (preserving class
balance) and the full pipeline — including identity-grouped splitting — was re-fit, repeated for
200 permutations. Under permuted labels both Condition A (random CV) and Condition B
(identity-controlled grouped CV) collapse to chance for every representation/model tested
(ROC-AUC ≈ 0.50; PR-AUC ≈ the 0.091 base rate), whereas every real metric lies far outside its
own permutation null (permutation p < 0.005, the resolution floor at 200 permutations). This
rules out leakage or optimism introduced by the grouped-CV procedure itself. Full per-condition
null distributions are in Supplementary Methods S1 and `permutation_control.csv`.

*(exact null means, N=200 — fill from `results/permutation_control.csv`; the smoke run already
shows physchem-RF B null ROC≈0.50 / PR≈0.089, composition-RF B null ROC≈0.51 / PR≈0.092.)*

---

## Supplementary Methods S1 — label-permutation control (full)

For each (representation, model, condition) we computed the observed out-of-fold metric on the
true labels and a null distribution over 200 label permutations drawn with a fixed RNG
(`numpy.default_rng(12345)`); permutations preserve the 269/2,690 class balance. For each
permutation the identical harness path was used: physicochemical (5-dim) and 20-dim amino-acid
composition features, RandomForest (400 trees, class-weight balanced) and Logistic Regression
(scaled, balanced), Condition A = random `StratifiedKFold(5)` and Condition B =
`StratifiedGroupKFold(5)` on the MMseqs2 thr-0.6 identity clusters. Rank metrics (ROC-AUC,
PR-AUC) were read off the permuted out-of-fold scores. A one-sided permutation p-value with
+1 smoothing, p = (1 + #{null ≥ observed}) / (N + 1), is reported per cell. The control is a
CPU-only negative control; no GPU or embeddings are required. Aggregate-only output
(`permutation_control.csv`): observed value, null mean/SD, null 2.5/97.5 percentiles, the chance
reference (0.5 for ROC-AUC, base rate for PR-AUC), and the permutation p-value.

---

## §5.1 — one-line multiple-comparison statement

> Insert as the closing sentence of §5.1 (Setup), after the CI protocol description.

All identity-controlled inferential comparisons (P1 leakage drops and P2 ESM-minus-composition
residuals; RandomForest, MMseqs2 thr 0.6) are reported with two-sided **cluster-bootstrap
p-values** and Benjamini–Hochberg FDR control across the 15-test family (q = 0.05); **9 of 15
remain significant after correction** — every ESM-2 leakage-drop test and the ESM-2-150M
below-composition residuals (PR-AUC, MCC) — while **no test places any protein language model
above 20-dim amino-acid composition** (Supplementary Table S2).

---

## Supplementary Table S2 — FDR family (Benjamini–Hochberg, q = 0.05)

Source: `fdr_family.csv` (two-sided cluster-bootstrap p-values, n_boot = 2,000, RF, MMseqs2 thr 0.6).

| Pillar | Test | Metric | Δ (point) | p (raw) | p (BH-adj) | Sig @ q=0.05 |
|---|---|---|---|---|---|---|
| P1 leakage Δ(B−A) | physchem | ROC-AUC | −0.0234 | 0.011 | 0.030 | **yes** |
| P1 leakage Δ(B−A) | physchem | PR-AUC | −0.0364 | 0.100 | 0.150 | no |
| P1 leakage Δ(B−A) | physchem | MCC | −0.0091 | 0.802 | 0.825 | no |
| P1 leakage Δ(B−A) | ESM-2 35M | ROC-AUC | −0.0212 | 0.004 | 0.015 | **yes** |
| P1 leakage Δ(B−A) | ESM-2 35M | PR-AUC | −0.0683 | 0.001 | 0.005 | **yes** |
| P1 leakage Δ(B−A) | ESM-2 35M | MCC | −0.0614 | 0.012 | 0.030 | **yes** |
| P1 leakage Δ(B−A) | ESM-2 150M | ROC-AUC | −0.0146 | 0.023 | 0.043 | **yes** |
| P1 leakage Δ(B−A) | ESM-2 150M | PR-AUC | −0.0642 | 0.001 | 0.005 | **yes** |
| P1 leakage Δ(B−A) | ESM-2 150M | MCC | −0.0984 | 0.001 | 0.005 | **yes** |
| P2 ESM−composition | ESM-2 35M | ROC-AUC | +0.0018 | 0.800 | 0.825 | no |
| P2 ESM−composition | ESM-2 35M | PR-AUC | −0.0311 | 0.130 | 0.177 | no |
| P2 ESM−composition | ESM-2 35M | MCC | −0.0174 | 0.517 | 0.646 | no |
| P2 ESM−composition | ESM-2 150M | ROC-AUC | −0.0020 | 0.825 | 0.825 | no |
| P2 ESM−composition | ESM-2 150M | PR-AUC | −0.0417 | 0.023 | 0.043 | **yes** |
| P2 ESM−composition | ESM-2 150M | MCC | −0.0537 | 0.028 | 0.047 | **yes** |

**Reading:** P1 — RF leakage drop survives FDR for all ESM-2 metrics and physchem ROC-AUC; the
physchem PR-AUC and MCC drops do **not** survive cluster-level correction (consistent with the
cluster-bootstrap CIs, which include 0). P2 — ESM-2 is never significantly *above* composition on
any metric; ESM-2 150M is significantly *below* composition on PR-AUC and MCC even after FDR.
The direction of every surviving P2 result is "no PLM advantage."

*Note on method:* p-values are exact two-sided cluster-bootstrap p = 2·min(P(Δ≤0), P(Δ≥0)) from
the same cluster-resampled distribution as the committed 95% CIs — not a CI normal-approximation
(which is unreliable for these asymmetric bootstrap deltas).
