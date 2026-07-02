#!/usr/bin/env python3
"""permutation_control.py (§4 negative control) — label-permutation test that the
honest-eval pipeline yields CHANCE performance under permuted labels, for BOTH
Condition A (random CV) and Condition B (identity-controlled grouped CV). This rules out
that the reported discrimination is a procedural artifact of the CV/grouping machinery:
if it were, permuted labels would still score above chance. It also gives a permutation
p-value for each real metric against its own null.

Reuses the honest_eval harness so the splits/models are identical to the main result.
AGGREGATE-ONLY: null summary stats + p-values; no sequences, no per-row scores."""
import os
import argparse, csv, json
import numpy as np
import honest_eval as he

CSV = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
CLU = "results/clusters_thr0.6.tsv"
AAS = "ACDEFGHIKLMNPQRSTVWY"; AIDX = {a: i for i, a in enumerate(AAS)}
RANK = ["roc_auc", "pr_auc"]
# (label, representation, model-name) — the headline P1/P2 baselines
SPECS = [("physchem_rf", "physchem", "rf"),
         ("physchem_logreg", "physchem", "logreg"),
         ("composition_rf", "composition", "rf")]


def comp_vec(seq):
    v = np.zeros(20)
    for ch in seq.strip().upper():
        if ch in AIDX:
            v[AIDX[ch]] += 1
    s = v.sum()
    return v / s if s > 0 else v


def metric_once(X, y, groups, factory, scale, cv_seed=0, k=5):
    """One Condition-A (groups=None) or Condition-B (groups) fit; return rank metrics."""
    _, mets, _ = he.run_condition(X, y, groups, factory, scale, [cv_seed], k)
    return {m: mets[0][m] for m in RANK}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--out", default="results/permutation_control.csv")
    args = ap.parse_args()

    rows, ids, y, physchem = he.load_data(CSV)
    y = np.asarray(y)
    comp = np.array([comp_vec(r["sequence"]) for r in rows])
    groups = he.read_clusters(CLU, ids)
    base = float(y.mean())
    reps = {"physchem": physchem, "composition": comp}
    models = {name: (factory, scale) for name, factory, scale in he.make_models()}
    print(f"[info] N={len(y)} pos={int(y.sum())} base={base:.4f} n_perm={args.n_perm}")

    out = []
    for label, rep, mname in SPECS:
        X = reps[rep]; factory, scale = models[mname]
        for cond, grp in [("A", None), ("B", groups)]:
            real = metric_once(X, y, grp, factory, scale)
            null = {m: [] for m in RANK}
            rng = np.random.default_rng(12345)
            for p in range(args.n_perm):
                yp = rng.permutation(y)               # permute labels (keep class balance)
                mp = metric_once(X, yp, grp, factory, scale)
                for m in RANK:
                    null[m].append(mp[m])
            for m in RANK:
                arr = np.array(null[m], float)
                # one-sided permutation p: P(null >= observed), with +1 smoothing
                pval = (1 + int((arr >= real[m]).sum())) / (args.n_perm + 1)
                out.append(dict(
                    spec=label, representation=rep, model=mname, condition=cond, metric=m,
                    real=round(real[m], 4),
                    null_mean=round(float(arr.mean()), 4), null_std=round(float(arr.std()), 4),
                    null_p2_5=round(float(np.percentile(arr, 2.5)), 4),
                    null_p97_5=round(float(np.percentile(arr, 97.5)), 4),
                    chance_ref=round(0.5 if m == "roc_auc" else base, 4),
                    perm_p_value=round(pval, 5), n_perm=args.n_perm))
                print(f"  [{label} {cond} {m}] real={real[m]:.3f} null={arr.mean():.3f}"
                      f"±{arr.std():.3f} (chance≈{(0.5 if m=='roc_auc' else base):.3f}) p={pval:.4f}")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    json.dump(dict(artifact_type="public_safe_aggregate_permutation_control",
                   analysis="§4 label-permutation negative control",
                   data_sha256=he.sha256(CSV), n_perm=args.n_perm, base_rate=base,
                   clusters_file=CLU,
                   claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim"),
              open(args.out.replace(".csv", "_manifest.json"), "w"), indent=2)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
