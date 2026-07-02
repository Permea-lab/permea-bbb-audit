#!/usr/bin/env python3
"""permutation_gap_control.py (§4 robustness check) — label-permutation test on the
Condition A MINUS Condition B GAP.

Question answered (distinct from permutation_control.py, which tests each condition
separately against chance): does the identity-controlled design (align tau=0.6) actually
REMOVE leakage that Condition A leaves in, or is the observed A-B gap just an artifact of
chance short-subsequence matches getting bucketed into the same cluster? If the latter,
then permuting labels — which destroys any real sequence->label signal while keeping the
cluster STRUCTURE intact — should still reproduce a gap of similar size. If the gap is a
real leakage effect, permuted-label gaps must collapse to ~0.

Statistic (per representation): gap = PR-AUC(Condition A, random CV)
                                     - PR-AUC(Condition B, identity-grouped CV),
single CV seed, RF (honest_eval rf factory: 400 trees, class_weight balanced, seed 42), k=5.
Two-sided permutation p = (1 + #{ |null gap| >= |observed gap| }) / (n_perm + 1).

Reuses the honest_eval harness (identical splits/models to the main result). Primary
endpoint per the manuscript: RF, PR-AUC, align tau=0.6. ESM omitted (heavy; physchem +
20-dim composition are the two model-matched baselines). AGGREGATE-ONLY: observed/null
summary stats only; no sequences, no per-row scores, no per-permutation dump."""
import os
import argparse, csv, json
import numpy as np
import honest_eval as he

CSV = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
CLU = "results/clusters_align_thr0.6.tsv"   # align tau=0.6 — manuscript primary threshold
ENDPOINT = "pr_auc"
CV_SEED = 0          # single fixed CV seed for observed AND null (same statistic both sides)
PERM_SEED = 12345    # fixed permutation RNG seed for reproducibility
AAS = "ACDEFGHIKLMNPQRSTVWY"; AIDX = {a: i for i, a in enumerate(AAS)}


def comp_vec(seq):
    v = np.zeros(20)
    for ch in seq.strip().upper():
        if ch in AIDX:
            v[AIDX[ch]] += 1
    s = v.sum()
    return v / s if s > 0 else v


def gap_once(X, y, groups, factory, scale, k=5, cv_seed=CV_SEED):
    """PR-AUC(Condition A: groups=None) - PR-AUC(Condition B: groups). Returns (gap, A, B)."""
    _, mA, _ = he.run_condition(X, y, None, factory, scale, [cv_seed], k)
    _, mB, _ = he.run_condition(X, y, groups, factory, scale, [cv_seed], k)
    a = mA[0][ENDPOINT]; b = mB[0][ENDPOINT]
    return a - b, a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--out", default="results/permutation_gap_control.csv")
    args = ap.parse_args()

    rows, ids, y, physchem = he.load_data(CSV)
    y = np.asarray(y)
    comp = np.array([comp_vec(r["sequence"]) for r in rows])
    groups = he.read_clusters(CLU, ids)
    nc = len(set(groups.tolist()))
    name, rf_factory, rf_scale = [m for m in he.make_models() if m[0] == "rf"][0]
    reps = {"physchem": physchem, "composition": comp}
    print(f"[info] N={len(y)} pos={int(y.sum())} clusters={nc} endpoint={ENDPOINT} "
          f"model={name} n_perm={args.n_perm} cv_seed={CV_SEED} perm_seed={PERM_SEED}")

    out = []
    summary = {}
    for rep_name, X in reps.items():
        obs_gap, obsA, obsB = gap_once(X, y, groups, rf_factory, rf_scale)
        null_gaps = np.empty(args.n_perm, float)
        rng = np.random.default_rng(PERM_SEED)   # reset per rep -> independent, reproducible
        for p in range(args.n_perm):
            yp = rng.permutation(y)               # destroy seq->label link; keep class balance
            g, _, _ = gap_once(X, yp, groups, rf_factory, rf_scale)
            null_gaps[p] = g
        nmean = float(null_gaps.mean()); nsd = float(null_gaps.std())
        # two-sided permutation p on the ABSOLUTE gap (matches the requested criterion)
        pval = (1 + int((np.abs(null_gaps) >= abs(obs_gap)).sum())) / (args.n_perm + 1)
        out.append(dict(
            representation=rep_name, model="rf", endpoint=ENDPOINT, method="align",
            threshold="0.6",
            observed_A=round(obsA, 4), observed_B=round(obsB, 4),
            observed_gap=round(obs_gap, 4),
            null_mean=round(nmean, 4), null_sd=round(nsd, 4),
            null_p2_5=round(float(np.percentile(null_gaps, 2.5)), 4),
            null_p97_5=round(float(np.percentile(null_gaps, 97.5)), 4),
            null_abs_max=round(float(np.abs(null_gaps).max()), 4),
            n_ge_observed=int((np.abs(null_gaps) >= abs(obs_gap)).sum()),
            perm_p_value=round(pval, 5), n_perm=args.n_perm,
            cv_seed=CV_SEED, perm_seed=PERM_SEED))
        summary[rep_name] = dict(observed_gap=round(obs_gap, 4),
                                 null_mean=round(nmean, 4), null_sd=round(nsd, 4),
                                 k=int((np.abs(null_gaps) >= abs(obs_gap)).sum()),
                                 perm_p_value=round(pval, 5))
        print(f"  [{rep_name}] observed gap(A-B)={obs_gap:+.4f} (A={obsA:.4f} B={obsB:.4f}) | "
              f"null mean={nmean:+.4f} sd={nsd:.4f} | p={pval:.4f}")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    json.dump(dict(artifact_type="public_safe_aggregate_permutation_gap_control",
                   analysis="§4 label-permutation control on the Condition A-B PR-AUC gap",
                   n_perm=args.n_perm, seed=PERM_SEED, cv_seed=CV_SEED, endpoint=ENDPOINT,
                   model="rf", method="align", threshold="0.6",
                   data_sha256=he.sha256(CSV), clusters_file=CLU, n_clusters=nc,
                   base_rate=float(y.mean()), per_representation=summary,
                   claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim"),
              open(args.out.replace(".csv", "_manifest.json"), "w"), indent=2)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
