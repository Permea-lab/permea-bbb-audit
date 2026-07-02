#!/usr/bin/env python3
"""nonsingleton_contribution.py (A-r2.1) — show the Condition-A leakage advantage is
concentrated in the NON-SINGLETON cluster minority. Reviewers note clusters are ~97%
singletons; defense is that identity leakage can only act on sequences that HAVE
cluster-mates, so the A-vs-B gap should live in the non-singleton subset.

Method (harness-consistent, reuses honest_eval):
  * Compute Condition-A (random/stratified CV) and Condition-B (identity-grouped CV)
    out-of-fold predictions with the SAME models/seeds as the main result.
  * Define singleton vs non-singleton membership from the cluster file (the same file
    used for grouping).
  * Evaluate rank metrics (ROC-AUC, PR-AUC) of the A and B OOF scores RESTRICTED to the
    singleton members and to the non-singleton members; report delta = A - B in each
    subset. Leakage advantage = A inflated over B; it should be ~0 on singletons and
    positive on non-singletons.
AGGREGATE-ONLY output: cluster-size counts + metric deltas. No sequences, no per-row scores."""
import os
import csv, json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import honest_eval as he

CSV = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
CLUSTERS = [("mmseqs_thr0.6", "results/clusters_thr0.6.tsv"),
            ("align_thr0.6", "results/clusters_align_thr0.6.tsv")]
EMB = {"esm2_35m": "private_embeddings/esm2_t12_35m.npy",
       "esm2_150m": "private_embeddings/esm2_t30_150m.npy"}
REPS = ["physchem", "esm2_35m", "esm2_150m"]
SEEDS = list(range(5))
K = 5
RANK = ["roc_auc", "pr_auc"]


class Args:
    pass


def rank_metrics(y, score):
    """ROC-AUC / PR-AUC on a (sub)set; nan if a single class present."""
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {"roc_auc": float(roc_auc_score(y, score)),
            "pr_auc": float(average_precision_score(y, score))}


def subset_scores(y, oofs, mask):
    """Average rank metrics over seeds, restricted to rows in `mask`."""
    ys = y[mask]
    acc = {k: [] for k in RANK}
    for oof in oofs:
        m = rank_metrics(ys, np.asarray(oof)[mask])
        for k in RANK:
            acc[k].append(m[k])
    return {k: float(np.nanmean(acc[k])) for k in RANK}


def main():
    rows, ids, y, physchem = he.load_data(CSV)
    y = np.asarray(y)
    n = len(y)

    dist_rows = []
    gap_rows = []
    for cmeth, cpath in CLUSTERS:
        groups = he.read_clusters(cpath, ids)
        sizes = np.bincount(groups)               # size of each cluster
        memsize = sizes[groups]                   # cluster size for each row
        nonsing = memsize > 1                     # row is in a non-singleton cluster
        sing = ~nonsing

        n_clusters = len(sizes)
        n_singleton_clusters = int((sizes == 1).sum())
        n_nonsingleton_clusters = int((sizes > 1).sum())
        n_seq_nonsingleton = int(nonsing.sum())
        n_pos_total = int(y.sum())
        n_pos_nonsingleton = int(y[nonsing].sum())
        n_pos_singleton = int(y[sing].sum())
        dist = dict(cluster_method=cmeth, n_sequences=n, n_clusters=n_clusters,
                    n_singleton_clusters=n_singleton_clusters,
                    pct_singleton_clusters=round(100.0 * n_singleton_clusters / n_clusters, 2),
                    n_nonsingleton_clusters=n_nonsingleton_clusters,
                    n_seq_in_nonsingleton=n_seq_nonsingleton,
                    pct_seq_in_nonsingleton=round(100.0 * n_seq_nonsingleton / n, 2),
                    max_cluster_size=int(sizes.max()),
                    n_pos_total=n_pos_total, n_pos_in_nonsingleton=n_pos_nonsingleton,
                    n_pos_in_singleton=n_pos_singleton)
        dist_rows.append(dist)
        print("[dist] %-14s clusters=%d singletons=%d (%.1f%%) nonsingleton_clusters=%d "
              "seq_in_nonsingleton=%d (%.1f%%) maxsize=%d pos_nonsingleton=%d/%d"
              % (cmeth, n_clusters, n_singleton_clusters,
                 dist["pct_singleton_clusters"], n_nonsingleton_clusters,
                 n_seq_nonsingleton, dist["pct_seq_in_nonsingleton"],
                 sizes.max(), n_pos_nonsingleton, n_pos_total))

        for rep in REPS:
            a = Args(); a.representation = rep; a.embeddings = EMB.get(rep)
            X = he.get_representation(a, rows, physchem)
            for name, factory, scale in he.make_models():
                # rf only: it is the headline model used in the main result and the model-matched
                # composition comparison; logreg on 640-dim ESM is single-threaded & non-converging
                # (max_iter cap) so it dominates runtime without changing the leakage conclusion.
                if name != "rf":
                    continue
                oA, _, _ = he.run_condition(X, y, None, factory, scale, SEEDS, K)
                oB, _, _ = he.run_condition(X, y, groups, factory, scale, SEEDS, K)
                for subset, mask in [("all", np.ones(n, bool)),
                                     ("singleton", sing), ("nonsingleton", nonsing)]:
                    sA = subset_scores(y, oA, mask)
                    sB = subset_scores(y, oB, mask)
                    for k in RANK:
                        gap_rows.append(dict(
                            cluster_method=cmeth, representation=rep, model=name,
                            metric=k, subset=subset,
                            n_seq=int(mask.sum()), n_pos=int(y[mask].sum()),
                            A_score=round(sA[k], 4), B_score=round(sB[k], 4),
                            delta_A_minus_B=round(sA[k] - sB[k], 4),
                            seeds=len(SEEDS), k=K))
                # console: the headline leakage-advantage contrast on PR-AUC
                dA_s = next(r for r in gap_rows if r["cluster_method"] == cmeth and r["representation"] == rep
                            and r["model"] == name and r["metric"] == "pr_auc" and r["subset"] == "singleton")
                dA_ns = next(r for r in gap_rows if r["cluster_method"] == cmeth and r["representation"] == rep
                             and r["model"] == name and r["metric"] == "pr_auc" and r["subset"] == "nonsingleton")
                print("  [%s/%s] PR-AUC A-B  singleton=%+.4f  nonsingleton=%+.4f"
                      % (rep, name, dA_s["delta_A_minus_B"], dA_ns["delta_A_minus_B"]))

    with open("results/a_r2_1_nonsingleton_contribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gap_rows[0].keys()))
        w.writeheader(); w.writerows(gap_rows)
    with open("results/a_r2_1_cluster_size_distribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dist_rows[0].keys()))
        w.writeheader(); w.writerows(dist_rows)
    json.dump(dict(artifact_type="public_safe_aggregate",
                   analysis="A-r2.1 non-singleton leakage contribution",
                   data_sha256=he.sha256(CSV), reps=REPS, seeds=len(SEEDS), k=K,
                   claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim"),
              open("results/a_r2_1_nonsingleton_contribution_manifest.json", "w"), indent=2)
    print("[done] wrote results/a_r2_1_nonsingleton_contribution.csv (+distribution, +manifest)")


if __name__ == "__main__":
    main()
