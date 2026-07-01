#!/usr/bin/env python3
"""enrichment_condB.py (C3) — top-k% enrichment of baseline ranking under Condition B
(identity-controlled grouped CV). Reuses the honest_eval harness so it is consistent with the
P1/P2 protocol. Answers the reviewer point that the ~9x enrichment counter-check must be computed
under Condition B, not random CV (A). Aggregate-only output (enrichment factors only; no per-row
scores or sequences).

Usage:
    python enrichment_condB.py <CSV> [OUT_CSV] [CLUSTER_TSV]
Defaults:
    OUT_CSV     = results/c3_enrichment_condB.csv
    CLUSTER_TSV = results/clusters_thr0.6.tsv   (mmseqs conservative; pass an align tsv for strict)
"""
import sys
import csv
import numpy as np
import honest_eval as he

CSV = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/c3_enrichment_condB.csv"
CLU = sys.argv[3] if len(sys.argv) > 3 else "results/clusters_thr0.6.tsv"

TOPK = [0.01, 0.05, 0.10]
SEEDS = list(range(5))
K = 5
EMB = {"esm2_35m": "private_embeddings/esm2_t12_35m.npy",
       "esm2_150m": "private_embeddings/esm2_t30_150m.npy"}


class Args:
    pass


def main():
    rows, ids, y, physchem = he.load_data(CSV)
    groups = he.read_clusters(CLU, ids)
    y = np.asarray(y)
    base = float(y.mean())  # positive base rate
    n = len(y)

    out = []
    for rep in ["physchem", "esm2_35m", "esm2_150m"]:
        a = Args()
        a.representation = rep
        a.embeddings = EMB.get(rep)
        X = he.get_representation(a, rows, physchem)
        for name, factory, scale in he.make_models():
            enr = {f: [] for f in TOPK}
            for s in SEEDS:
                # Condition B = grouped CV; oof[0] are the out-of-fold scores for this seed
                oB, mB, tB = he.run_condition(X, y, groups, factory, scale, [s], K)
                score = np.asarray(oB[0], float)
                order = np.argsort(-score)  # high score first
                for frac in TOPK:
                    ntop = max(1, int(round(frac * n)))
                    prec = float(y[order[:ntop]].mean())
                    enr[frac].append(prec / base if base > 0 else float("nan"))
            for frac in TOPK:
                v = np.array(enr[frac], float)
                out.append(dict(
                    representation=rep, model=name, condition="B", clusters=CLU,
                    topk_frac=frac,
                    enrichment_mean=round(float(np.nanmean(v)), 3),
                    enrichment_sd=round(float(np.nanstd(v)), 3),
                    base_rate=round(base, 4), seeds=len(SEEDS), k=K))

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("[c3] wrote", OUT, len(out), "rows; base_rate=%.4f" % base)
    # quick console view of the headline top-5% cells
    for r in out:
        if r["topk_frac"] == 0.05:
            print("  top5%% enrichment  %-9s %-14s = %.2fx (+/-%.2f)"
                  % (r["model"], r["representation"], r["enrichment_mean"], r["enrichment_sd"]))


if __name__ == "__main__":
    main()
