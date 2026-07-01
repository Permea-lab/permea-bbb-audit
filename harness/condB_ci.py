#!/usr/bin/env python3
"""condB_ci.py (A3) — standalone Condition-B bootstrap 95% CIs for ROC-AUC/PR-AUC/MCC,
computed on the harness's own freshly-fit B out-of-fold predictions (seed 0, mmseqs thr0.6),
so they are consistent with the new identity-cluster protocol. Aggregate-only output."""
import sys, csv
import numpy as np
import honest_eval as he

CSV = sys.argv[1]
OUT = sys.argv[2]
CLU = "results/clusters_thr0.6.tsv"
THR = "0.6"
NBOOT = 2000
EMB = {"esm2_35m": "private_embeddings/esm2_t12_35m.npy",
       "esm2_150m": "private_embeddings/esm2_t30_150m.npy"}


class Args:
    pass


out = []
rows, ids, y, physchem = he.load_data(CSV)
for rep in ["physchem", "esm2_35m", "esm2_150m"]:
    a = Args()
    a.representation = rep
    a.embeddings = EMB.get(rep)
    X = he.get_representation(a, rows, physchem)
    groups = he.read_clusters(CLU, ids)
    resample = he.make_cluster_resampler(groups)
    for name, factory, scale in he.make_models():
        oB, mB, tB = he.run_condition(X, y, groups, factory, scale, [0], 5)
        oof, thr = oB[0], tB[0]
        rng = np.random.default_rng(0)
        n = len(y)
        acc = {"roc_auc": [], "pr_auc": [], "mcc": []}
        for _ in range(NBOOT):
            idx = resample(rng, n)
            if len(np.unique(y[idx])) < 2:
                continue
            m = he.metrics_at(y[idx], oof[idx], thr)
            for k in acc:
                acc[k].append(m[k])
        full = he.metrics_at(y, oof, thr)
        for k in acc:
            d = np.array(acc[k], float)
            out.append(dict(representation=rep, model=name, metric=k, method="mmseqs",
                threshold_label=THR, condB_point=round(full[k], 4),
                ci_lo=round(float(np.nanpercentile(d, 2.5)), 4),
                ci_hi=round(float(np.nanpercentile(d, 97.5)), 4),
                n_boot=NBOOT, note="seed0_B_oof"))

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
print("[condB_ci] wrote", OUT, len(out), "rows")
