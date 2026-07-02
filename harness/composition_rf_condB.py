#!/usr/bin/env python3
"""composition_rf_condB.py — model-matched P2: 20-dim AA composition with the SAME RF
(honest_eval rf factory: 400 trees, class_weight balanced, random_state 42) under Condition B
(identity-controlled, mmseqs thr0.6), and paired ESM-minus-composition residuals.
AGGREGATE-ONLY output. Reads sequences only to build composition features (never emitted)."""
import sys, csv, os
import numpy as np
import honest_eval as he

CSV = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
CLU = os.environ.get("C2_CLU", "results/clusters_thr0.6.tsv")
# PUB/embedding overrides via env so C2 can redirect output to scratch and feed alt-readout
# embeddings WITHOUT touching the committed defaults (same care as A1; no public-repo overwrite).
PUB = os.environ.get("C2_PUB", "results/a1_p2_clusterboot")
E35 = os.environ.get("C2_E35", "private_embeddings/esm2_t12_35m.npy")
E150 = os.environ.get("C2_E150", "private_embeddings/esm2_t30_150m.npy")
OUT_NAME = os.environ.get("C2_OUT_NAME", "composition_rf_condB.csv")
SEEDS = [0, 1, 2, 3, 4]
K = 5
NBOOT = 2000
METS = ["roc_auc", "pr_auc", "mcc"]

AAS = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AAS)}


def comp_vec(seq):
    v = np.zeros(20)
    for ch in seq.strip().upper():
        if ch in AIDX:
            v[AIDX[ch]] += 1
    s = v.sum()
    return v / s if s > 0 else v


rows, ids, y, physchem = he.load_data(CSV)
comp = np.array([comp_vec(r["sequence"]) for r in rows])
assert comp.shape == (len(rows), 20), comp.shape
# persist composition features PRIVATELY (server only, not public dir)
os.makedirs("private_embeddings", exist_ok=True)
np.save("private_embeddings/composition_20d.npy", comp)

groups = he.read_clusters(CLU, ids)
resample = he.make_cluster_resampler(groups)
name, rf_factory, rf_scale = [m for m in he.make_models() if m[0] == "rf"][0]
print("[info] RF factory=%s scale=%s N=%d pos=%d clusters=%d" % (name, rf_scale, len(y), int(y.sum()), len(set(groups.tolist()))))


def oof_B(X):
    o, m, t = he.run_condition(X, y, groups, rf_factory, rf_scale, [0], K)
    return o[0], t[0]


def boot_single(oof, thr):
    rng = np.random.default_rng(0)
    n = len(y)
    acc = {k: [] for k in METS}
    for _ in range(NBOOT):
        idx = resample(rng, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = he.metrics_at(y[idx], oof[idx], thr)
        for k in METS:
            acc[k].append(m[k])
    full = he.metrics_at(y, oof, thr)
    return {k: (round(full[k], 4), round(float(np.nanpercentile(acc[k], 2.5)), 4),
                round(float(np.nanpercentile(acc[k], 97.5)), 4)) for k in METS}


def boot_resid(oofE, thrE, oofC, thrC):
    rng = np.random.default_rng(0)
    n = len(y)
    acc = {k: [] for k in METS}
    for _ in range(NBOOT):
        idx = resample(rng, n)
        if len(np.unique(y[idx])) < 2:
            continue
        mE = he.metrics_at(y[idx], oofE[idx], thrE)
        mC = he.metrics_at(y[idx], oofC[idx], thrC)
        for k in METS:
            acc[k].append(mE[k] - mC[k])
    fE = he.metrics_at(y, oofE, thrE)
    fC = he.metrics_at(y, oofC, thrC)
    return {k: (round(fE[k] - fC[k], 4), round(float(np.nanpercentile(acc[k], 2.5)), 4),
                round(float(np.nanpercentile(acc[k], 97.5)), 4)) for k in METS}


# composition-RF: 5-seed B mean (table-format) + seed0 standalone CI
oC, mC, tC = he.run_condition(comp, y, groups, rf_factory, rf_scale, SEEDS, K)
compB_mean5 = {k: round(he.agg(mC, k)[0], 4) for k in METS}
oofC0, thrC0 = oC[0], tC[0]
compB_ci = boot_single(oofC0, thrC0)

# ESM seed0 B OOF for residuals
oof35, thr35 = oof_B(np.load(E35))
oof150, thr150 = oof_B(np.load(E150))
res35 = boot_resid(oof35, thr35, oofC0, thrC0)
res150 = boot_resid(oof150, thr150, oofC0, thrC0)

# write composition_rf_condB.csv (aggregate-only)
os.makedirs(PUB, exist_ok=True)
out = os.path.join(PUB, OUT_NAME)
fields = ["metric", "representation", "model", "method", "threshold_label", "seeds", "n_boot",
          "comp_rf_B_mean5", "comp_rf_B_point_s0", "comp_rf_B_ci_lo", "comp_rf_B_ci_hi",
          "esm35_minus_comp_delta", "esm35_ci_lo", "esm35_ci_hi",
          "esm150_minus_comp_delta", "esm150_ci_lo", "esm150_ci_hi"]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for k in METS:
        cp, clo, chi = compB_ci[k]
        e35 = res35[k]
        e150 = res150[k]
        w.writerow(dict(metric=k, representation="composition_20d", model="rf", method="mmseqs",
            threshold_label="0.6", seeds=len(SEEDS), n_boot=NBOOT,
            comp_rf_B_mean5=compB_mean5[k], comp_rf_B_point_s0=cp, comp_rf_B_ci_lo=clo, comp_rf_B_ci_hi=chi,
            esm35_minus_comp_delta=e35[0], esm35_ci_lo=e35[1], esm35_ci_hi=e35[2],
            esm150_minus_comp_delta=e150[0], esm150_ci_lo=e150[1], esm150_ci_hi=e150[2]))
print("[done] wrote", out)
for k in METS:
    print("  %-8s compRF_B=%.4f [%.4f,%.4f] | esm35-comp=%+.4f [%.4f,%.4f] | esm150-comp=%+.4f [%.4f,%.4f]"
          % (k, compB_ci[k][0], compB_ci[k][1], compB_ci[k][2],
             res35[k][0], res35[k][1], res35[k][2], res150[k][0], res150[k][1], res150[k][2]))
