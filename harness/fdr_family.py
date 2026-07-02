#!/usr/bin/env python3
"""fdr_family.py (§5.1 multiple-comparison control) — assemble the family of identity-controlled
inferential tests (P1 leakage drops + P2 ESM-minus-composition residuals), compute a two-sided
CLUSTER-bootstrap p-value for each, and apply Benjamini-Hochberg FDR (q=0.05).

Why bootstrap p-values (not the CI normal-approx): the paired cluster-bootstrap deltas are
asymmetric, so a CI-derived z-test disagrees with the percentile CI. We compute the exact
bootstrap two-sided p = 2*min(P(delta<=0), P(delta>=0)) from the resampled delta distribution,
fully consistent with the committed cluster-bootstrap CIs (same resampler, same n_boot, seed 0).

AGGREGATE-ONLY. Headline clustering = mmseqs thr 0.6. RF model (the headline / model-matched one)."""
import os
import csv, json
import numpy as np
import honest_eval as he

CSV = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
CLU = "results/clusters_thr0.6.tsv"
E35 = "private_embeddings/esm2_t12_35m.npy"
E150 = "private_embeddings/esm2_t30_150m.npy"
NBOOT = 2000
METS = ["roc_auc", "pr_auc", "mcc"]
AAS = "ACDEFGHIKLMNPQRSTVWY"; AIDX = {a: i for i, a in enumerate(AAS)}


def comp_vec(seq):
    v = np.zeros(20)
    for ch in seq.strip().upper():
        if ch in AIDX:
            v[AIDX[ch]] += 1
    s = v.sum()
    return v / s if s > 0 else v


def boot_p(delta_samples):
    """two-sided cluster-bootstrap p with +1 smoothing; delta_samples = resampled deltas."""
    d = np.asarray(delta_samples, float)
    d = d[~np.isnan(d)]
    n = len(d)
    p_le = (1 + int((d <= 0).sum())) / (n + 1)
    p_ge = (1 + int((d >= 0).sum())) / (n + 1)
    return min(1.0, 2 * min(p_le, p_ge))


def bh_fdr(pvals, q=0.05):
    """Benjamini-Hochberg: return (adjusted_p[], reject[]) aligned to input order."""
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); ranked = p[order]
    adj = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        prev = min(prev, val)
        adj[i] = prev
    adj_out = np.empty(m); adj_out[order] = np.minimum(adj, 1.0)
    reject = adj_out <= q
    return adj_out, reject


def main():
    rows, ids, y, physchem = he.load_data(CSV)
    y = np.asarray(y)
    comp = np.array([comp_vec(r["sequence"]) for r in rows])
    groups = he.read_clusters(CLU, ids)
    resample = he.make_cluster_resampler(groups)
    _, rf, scale = [m for m in he.make_models() if m[0] == "rf"][0]

    def oof_AB(X):
        oA, _, tA = he.run_condition(X, y, None, rf, scale, [0], 5)
        oB, _, tB = he.run_condition(X, y, groups, rf, scale, [0], 5)
        return (oA[0], tA[0]), (oB[0], tB[0])

    reps = {"physchem": physchem, "esm2_35m": np.load(E35), "esm2_150m": np.load(E150)}
    print("[info] computing seed-0 OOF (A & B) for physchem, esm35, esm150, composition ...")
    AB = {r: oof_AB(X) for r, X in reps.items()}
    (_, (oofC, thrC)) = oof_AB(comp)  # composition Condition-B oof for P2 residuals

    rng = np.random.default_rng(0)
    n = len(y)
    # one shared set of bootstrap cluster-resamples -> paired across all tests
    idxs = [resample(rng, n) for _ in range(NBOOT)]

    family = []  # each: dict(pillar, test, representation, metric, point, p_raw)

    # ---- P1: leakage drop Delta(B - A), RF, per representation/metric ----
    for rep in ["physchem", "esm2_35m", "esm2_150m"]:
        (oA, tA), (oB, tB) = AB[rep]
        point = {m: he.metrics_at(y, oB, tB)[m] - he.metrics_at(y, oA, tA)[m] for m in METS}
        samp = {m: [] for m in METS}
        for idx in idxs:
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            mA = he.metrics_at(yb, oA[idx], tA); mB = he.metrics_at(yb, oB[idx], tB)
            for m in METS:
                samp[m].append(mB[m] - mA[m])
        for m in METS:
            family.append(dict(pillar="P1_leakage_B_minus_A", test=f"{rep}",
                               representation=rep, metric=m,
                               point=round(point[m], 4), p_raw=boot_p(samp[m])))

    # ---- P2: ESM minus composition residual, Condition B, RF, per esm/metric ----
    for rep in ["esm2_35m", "esm2_150m"]:
        (_, (oE, tE)) = AB[rep]
        point = {m: he.metrics_at(y, oE, tE)[m] - he.metrics_at(y, oofC, thrC)[m] for m in METS}
        samp = {m: [] for m in METS}
        for idx in idxs:
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            mE = he.metrics_at(yb, oE[idx], tE); mC = he.metrics_at(yb, oofC[idx], thrC)
            for m in METS:
                samp[m].append(mE[m] - mC[m])
        for m in METS:
            family.append(dict(pillar="P2_esm_minus_composition", test=f"{rep}_minus_comp",
                               representation=rep, metric=m,
                               point=round(point[m], 4), p_raw=boot_p(samp[m])))

    # ---- Benjamini-Hochberg across the whole family ----
    praw = [f["p_raw"] for f in family]
    padj, reject = bh_fdr(praw, q=0.05)
    for f, pa, rj in zip(family, padj, reject):
        f["p_raw"] = round(f["p_raw"], 5)
        f["p_adj_bh"] = round(float(pa), 5)
        f["reject_h0_q0.05"] = bool(rj)

    with open("results/fdr_family.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(family[0].keys())); w.writeheader(); w.writerows(family)

    n_tests = len(family)
    n_sig = int(sum(f["reject_h0_q0.05"] for f in family))
    p1 = [f for f in family if f["pillar"].startswith("P1")]
    p2 = [f for f in family if f["pillar"].startswith("P2")]
    p1_sig = sum(f["reject_h0_q0.05"] for f in p1)
    p2_sig = sum(f["reject_h0_q0.05"] for f in p2)
    summary = dict(n_tests=n_tests, n_significant_after_bh=n_sig, q=0.05, n_boot=NBOOT,
                   p1_tests=len(p1), p1_significant=p1_sig,
                   p2_tests=len(p2), p2_significant=p2_sig,
                   clustering="mmseqs_thr0.6", model="rf")
    json.dump(dict(artifact_type="public_safe_aggregate_fdr", summary=summary,
                   data_sha256=he.sha256(CSV),
                   method="two-sided cluster-bootstrap p-values, Benjamini-Hochberg FDR q=0.05",
                   claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim"),
              open("results/fdr_family_manifest.json", "w"), indent=2)
    print(f"[done] wrote results/fdr_family.csv  ({n_tests} tests, {n_sig} significant after BH q=0.05)")
    for f in family:
        print(f"  {f['pillar']:24s} {f['representation']:10s} {f['metric']:8s} "
              f"point={f['point']:+.4f} p={f['p_raw']:.4f} p_adj={f['p_adj_bh']:.4f} "
              f"{'SIG' if f['reject_h0_q0.05'] else 'ns'}")
    print(f"[summary] P1 {p1_sig}/{len(p1)} sig | P2 {p2_sig}/{len(p2)} sig | total {n_sig}/{n_tests}")


if __name__ == "__main__":
    main()
