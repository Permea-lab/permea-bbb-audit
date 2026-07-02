#!/usr/bin/env python3
"""matched_negative_probe.py (B-r2.1) — show the apparent positives-vs-negatives
discrimination shrinks when negatives are MATCHED to positives (length, optionally
composition) instead of drawn as random proteins. Turns the §5.3 reframe from
assertion into demonstration: much of the "signal" is the curated-pool-vs-random-protein
gap, not transport-relevant biology.

Method:
  * positives = label 1, negatives = label 0.
  * RANDOM probe: positives vs an equal-size random sample of negatives.
  * MATCHED probe: positives vs an equal-size negative set chosen by nearest-neighbour
    matching (without replacement) on standardized features (length only; and
    length+AA-composition). Same positives, same balance — only the negative pool changes.
  * RF (honest_eval factory) under stratified 5-fold CV x 5 seeds; report ROC-AUC / PR-AUC
    mean+/-sd for both feature sets (physchem, composition), and the metric DROP under matching.
AGGREGATE-ONLY output: AUC summaries and drops; no sequences, no per-row scores."""
import os
import csv, json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import honest_eval as he

CSV = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
SEEDS = list(range(5))
K = 5
AAS = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AAS)}


def comp_vec(seq):
    v = np.zeros(20)
    for ch in seq.strip().upper():
        if ch in AIDX:
            v[AIDX[ch]] += 1
    s = v.sum()
    return v / s if s > 0 else v


def cv_auc(X, y, seeds=SEEDS, k=K):
    """RF (honest_eval rf factory) OOF AUCs averaged over seeds; returns (roc_mean,roc_sd,pr_mean,pr_sd)."""
    _, rf_factory, rf_scale = [m for m in he.make_models() if m[0] == "rf"][0]
    rocs, prs = [], []
    for s in seeds:
        sp = StratifiedKFold(k, shuffle=True, random_state=s)
        oof = he.oof_predict(X, y, sp, (), rf_factory, rf_scale)
        rocs.append(roc_auc_score(y, oof))
        prs.append(average_precision_score(y, oof))
    return (float(np.mean(rocs)), float(np.std(rocs)),
            float(np.mean(prs)), float(np.std(prs)))


def nearest_match(pos_feat, neg_feat, rng):
    """Greedy nearest-neighbour match without replacement on standardized features.
    For each positive (random order) pick the closest still-available negative.
    Returns indices into the negative array (len == n_pos)."""
    mu = np.concatenate([pos_feat, neg_feat]).mean(0)
    sd = np.concatenate([pos_feat, neg_feat]).std(0); sd[sd == 0] = 1.0
    P = (pos_feat - mu) / sd
    Nf = (neg_feat - mu) / sd
    avail = np.ones(len(Nf), bool)
    chosen = []
    order = rng.permutation(len(P))
    for pi in order:
        d = ((Nf - P[pi]) ** 2).sum(1)
        d[~avail] = np.inf
        j = int(np.argmin(d))
        chosen.append(j); avail[j] = False
    return np.array(chosen)


def assemble(pos_X, neg_X, neg_idx):
    X = np.vstack([pos_X, neg_X[neg_idx]])
    y = np.concatenate([np.ones(len(pos_X), int), np.zeros(len(neg_idx), int)])
    return X, y


def main():
    rows, ids, y, physchem = he.load_data(CSV)
    y = np.asarray(y)
    comp = np.array([comp_vec(r["sequence"]) for r in rows])
    length = physchem[:, 0:1]  # PHYSCHEM_COLS[0] == "length"

    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = len(pos)
    print("[info] N=%d pos=%d neg=%d  (matched/random subsets balanced at %d vs %d)"
          % (len(y), n_pos, len(neg), n_pos, n_pos))

    feat_sets = {"physchem": physchem, "composition": comp}
    match_keys = {"length": length, "length+composition": np.hstack([length, comp])}

    out = []
    for fname, F in feat_sets.items():
        posF = F[pos]; negF = F[neg]

        # RANDOM baseline: positives vs equal-size random negatives, averaged over seeds
        rrocs, rprs = [], []
        for s in SEEDS:
            rng = np.random.default_rng(1000 + s)
            ridx = rng.choice(len(neg), size=n_pos, replace=False)
            X, yy = assemble(posF, negF, ridx)
            rm, rs_, pm, ps = cv_auc(X, yy, seeds=[s])
            rrocs.append(rm); rprs.append(pm)
        rand_roc_m, rand_roc_sd = float(np.mean(rrocs)), float(np.std(rrocs))
        rand_pr_m, rand_pr_sd = float(np.mean(rprs)), float(np.std(rprs))
        out.append(dict(feature_set=fname, matching="random", match_on="-",
                        roc_auc=round(rand_roc_m, 4), roc_sd=round(rand_roc_sd, 4),
                        pr_auc=round(rand_pr_m, 4), pr_sd=round(rand_pr_sd, 4),
                        n_pos=n_pos, n_neg=n_pos, drop_roc_vs_random=0.0, drop_pr_vs_random=0.0))
        print("  [%s] random        ROC=%.4f+/-%.4f  PR=%.4f+/-%.4f"
              % (fname, rand_roc_m, rand_roc_sd, rand_pr_m, rand_pr_sd))

        # MATCHED probes: nearest-match negatives on each match key
        for mname, mkey in match_keys.items():
            pos_mk = mkey[pos]; neg_mk = mkey[neg]
            mrocs, mprs = [], []
            for s in SEEDS:
                rng = np.random.default_rng(2000 + s)
                midx = nearest_match(pos_mk, neg_mk, rng)
                X, yy = assemble(posF, negF, midx)
                rm, rs_, pm, ps = cv_auc(X, yy, seeds=[s])
                mrocs.append(rm); mprs.append(pm)
            m_roc_m, m_roc_sd = float(np.mean(mrocs)), float(np.std(mrocs))
            m_pr_m, m_pr_sd = float(np.mean(mprs)), float(np.std(mprs))
            out.append(dict(feature_set=fname, matching="matched", match_on=mname,
                            roc_auc=round(m_roc_m, 4), roc_sd=round(m_roc_sd, 4),
                            pr_auc=round(m_pr_m, 4), pr_sd=round(m_pr_sd, 4),
                            n_pos=n_pos, n_neg=n_pos,
                            drop_roc_vs_random=round(rand_roc_m - m_roc_m, 4),
                            drop_pr_vs_random=round(rand_pr_m - m_pr_m, 4)))
            print("  [%s] matched(%s) ROC=%.4f+/-%.4f  PR=%.4f+/-%.4f  | dROC=%+.4f dPR=%+.4f"
                  % (fname, mname, m_roc_m, m_roc_sd, m_pr_m, m_pr_sd,
                     m_roc_m - rand_roc_m, m_pr_m - rand_pr_m))

    with open("results/b_r2_1_matched_negative.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    json.dump(dict(artifact_type="public_safe_aggregate",
                   analysis="B-r2.1 matched-negative sensitivity probe",
                   data_sha256=he.sha256(CSV), seeds=len(SEEDS), k=K,
                   note="balanced pos-vs-neg; matched negatives chosen by greedy nearest-neighbour "
                        "without replacement on standardized features",
                   claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim"),
              open("results/b_r2_1_matched_negative_manifest.json", "w"), indent=2)
    print("[done] wrote results/b_r2_1_matched_negative.csv (+manifest)")


if __name__ == "__main__":
    main()
