#!/usr/bin/env python3
"""
confound_probe.py — Paper 1 pillars P2 & P3 (construct-validity probes).
Aggregate-only outputs. Runs on CPU in seconds; no GPU, no embeddings needed.

P2 (representation inflation): how much discrimination comes from RAW amino-acid
    composition alone (20-dim freq), vs length alone, vs nothing? If composition ≈
    full models, the benchmark is largely a composition-discrimination task.
P3 (assumed-negative confound): are positives/negatives matched in length/composition,
    or can a near-trivial feature separate them (=> the task is partly curated-pool vs
    random-protein, not penetration)?

Usage:
  python confound_probe.py --data DATA.csv --out confound_probe.csv
"""
import argparse, csv, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

AAS = "ACDEFGHIKLMNPQRSTVWY"

def cv_auc(X, y, seed=0):
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof)

def composition(s):
    v = np.zeros(20)
    for c in s:
        if c in AAS:
            v[AAS.index(c)] += 1
    return v / max(len(s), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="confound_probe.csv")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.data)))
    y = np.array([int(r["label"]) for r in rows])
    seqs = [r["sequence"] for r in rows]
    length = np.array([float(r["length"]) for r in rows])
    physchem = np.array([[float(r[c]) for c in ["length","charge","gravy","pI","aromaticity"]] for r in rows])
    comp = np.array([composition(s) for s in seqs])
    base = y.mean()

    reps = {"length_only": length, "composition_only": comp, "physchem5": physchem}
    out = []
    for name, X in reps.items():
        rocs, prs = zip(*[cv_auc(X, y, s) for s in range(args.seeds)])
        out.append(dict(probe=name, dim=(1 if X.ndim==1 else X.shape[1]),
                        roc_auc=round(float(np.mean(rocs)),4), roc_std=round(float(np.std(rocs)),4),
                        pr_auc=round(float(np.mean(prs)),4), pr_baseline=round(float(base),4)))

    # length distribution by class (P3)
    Lp, Ln = length[y==1], length[y==0]
    dist = dict(pos_n=int((y==1).sum()), neg_n=int((y==0).sum()),
                pos_len_mean=round(float(Lp.mean()),2), neg_len_mean=round(float(Ln.mean()),2),
                pos_len_median=float(np.median(Lp)), neg_len_median=float(np.median(Ln)))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    json.dump(dict(length_distribution=dist,
                   interpretation="If composition_only ROC ≈ physchem5/PLM ROC => benchmark is "
                                  "largely composition discrimination (P2). If length_only ROC>>0.5 "
                                  "and pos/neg length differ => assumed-negative confound (P3).",
                   claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim"),
              open(args.out.replace(".csv","_notes.json"), "w"), indent=2)

    print(f"{'probe':18}{'dim':>5}{'ROC':>8}{'PR-AUC':>9}   (PR baseline={base:.3f})")
    for r in out:
        print(f"{r['probe']:18}{r['dim']:>5}{r['roc_auc']:>8.3f}{r['pr_auc']:>9.3f}")
    print(f"\nlength: POS mean={dist['pos_len_mean']} | NEG mean={dist['neg_len_mean']}  (P3 confound if these differ)")
    print(f"[done] wrote {args.out}")

if __name__ == "__main__":
    main()
