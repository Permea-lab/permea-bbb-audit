#!/usr/bin/env python3
"""aggregate_p006.py — collate honest_eval + confound outputs into the PUBLIC
p_signal_006_leakage_audit dir. AGGREGATE-ONLY; refuses to emit sequence/row-level content.
Safe to run repeatedly (Track A and Track B both call it); globs whatever eval CSVs exist."""
import csv, json, glob, os, sys, hashlib, datetime
import numpy as np

EXP = "."
RES = os.path.join(EXP, "results")
PUB = "results/p_signal_006_leakage_audit"
CSV_DATA = os.environ.get("PERMEA_DATA", "data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv")
EMB = {"esm2_t12_35m": EXP + "/private_embeddings/esm2_t12_35m.npy",
       "esm2_t30_150m": EXP + "/private_embeddings/esm2_t30_150m.npy",
       "esm2_t33_650m": EXP + "/private_embeddings/esm2_t33_650m.npy"}
os.makedirs(PUB, exist_ok=True)


def parse_name(path):
    b = os.path.basename(path)[len("p006_eval_"):-len(".csv")]
    s20 = b.endswith("_seeds20")
    if s20:
        b = b[:-len("_seeds20")]
    rep_method, thr = b.rsplit("_thr", 1)
    rep, method = rep_method.rsplit("_", 1)
    return rep, method, thr, s20


def read_csv_rows(path):
    try:
        with open(path) as f:
            return list(csv.DictReader(f))
    except Exception as e:
        sys.stderr.write("skip %s: %s\n" % (path, e))
        return []


rows, seedrows = [], []
for p in sorted(glob.glob(os.path.join(RES, "p006_eval_*.csv"))):
    rep, method, thr, s20 = parse_name(p)
    recs = read_csv_rows(p)
    if not recs:
        continue
    for r in recs:
        r["method"] = method
    (seedrows if s20 else rows).extend(recs)

# GUARDRAIL: aggregate-only
for r in rows[:1]:
    bad = [k for k in r if k.lower() in ("sequence", "sequence_id", "oof", "prediction", "y_pred")]
    if bad:
        sys.exit("GUARDRAIL FAIL: row-level column in aggregate: %s" % bad)

written = []


def write_csv(name, recs, fields=None):
    if not recs:
        return None
    fields = fields or list(recs[0].keys())
    with open(os.path.join(PUB, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    return name


written.append(write_csv("all_metrics_long.csv", rows + seedrows))

PILL = {"physchem": "p1_physchem_A_vs_B.csv", "esm2_35m": "p2_esm2_35m_A_vs_B.csv",
        "esm2_150m": "p3_esm2_150m_A_vs_B.csv", "esm2_650m": "p4_esm2_650m_A_vs_B.csv"}
COLS = ["representation", "model", "metric", "method", "threshold_label", "A_mean", "A_std",
        "B_mean", "B_std", "delta_point", "delta_boot_median", "delta_ci_lo", "delta_ci_hi",
        "ci_excludes_zero", "n_clusters", "seeds", "k"]
for rep, fname in PILL.items():
    recs = [r for r in rows if r["representation"] == rep and r["method"] == "mmseqs"]
    if recs:
        written.append(write_csv(fname, recs, COLS))

# mmseqs vs align contrast — physchem RF, roc_auc/pr_auc/mcc
contrast = []
for thr in sorted({r["threshold_label"] for r in rows if r["representation"] == "physchem"}):
    for met in ("roc_auc", "pr_auc", "mcc"):
        d = {}
        for method in ("mmseqs", "align"):
            sel = [r for r in rows if r["representation"] == "physchem" and r["model"] == "rf"
                   and r["method"] == method and r["threshold_label"] == thr and r["metric"] == met]
            if sel:
                d[method] = sel[0]
        if "mmseqs" in d and "align" in d:
            contrast.append(dict(metric=met, threshold_label=thr, model="rf",
                mmseqs_delta=d["mmseqs"]["delta_point"], mmseqs_ci_lo=d["mmseqs"]["delta_ci_lo"],
                mmseqs_ci_hi=d["mmseqs"]["delta_ci_hi"], align_delta=d["align"]["delta_point"],
                align_ci_lo=d["align"]["delta_ci_lo"], align_ci_hi=d["align"]["delta_ci_hi"]))
if contrast:
    written.append(write_csv("mmseqs_vs_align_contrast.csv", contrast))

if seedrows:
    written.append(write_csv("seed_stability_seeds20.csv", seedrows,
        ["representation", "model", "metric", "method", "threshold_label",
         "A_mean", "A_std", "B_mean", "B_std", "seeds"]))

# confound + condB CI copies (already aggregate)
for src, dst in [("p006_confound_probe.csv", "composition_length_confound.csv"),
                 ("confound_probe.csv", "composition_length_confound.csv"),
                 ("p006_condB_ci.csv", "condB_bootstrap_ci.csv")]:
    sp = os.path.join(RES, src)
    dp = os.path.join(PUB, dst)
    if os.path.exists(sp) and not os.path.exists(dp):
        recs = read_csv_rows(sp)
        if recs:
            written.append(write_csv(dst, recs))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(8192), b""):
            h.update(c)
    return h.hexdigest()


shapes = {}
for k, p in EMB.items():
    if os.path.exists(p):
        shapes[k] = list(np.load(p, mmap_mode="r").shape)

import sklearn
env = dict(python=sys.version.split()[0], numpy=np.__version__, sklearn=sklearn.__version__)
try:
    import torch
    env["torch"] = torch.__version__
    env["cuda"] = bool(torch.cuda.is_available())
except Exception:
    pass

man = dict(artifact_type="public_safe_aggregate_leakage_audit", task="p_signal_006_leakage_audit",
    generated_utc=datetime.datetime.utcnow().isoformat() + "Z",
    dataset=os.path.basename(CSV_DATA), dataset_sha256=sha256(CSV_DATA),
    embedding_shapes=shapes, cluster_methods=["mmseqs", "align"],
    thresholds=sorted({r["threshold_label"] for r in rows}),
    seeds_headline=5, seeds_stability=20, n_boot=2000, k=5,
    models=["dummy", "logreg", "rf"],
    metrics=["roc_auc", "pr_auc", "mcc", "f1", "balanced_acc", "precision", "recall"],
    condition_A="StratifiedKFold (random)",
    condition_B="StratifiedGroupKFold (identity-controlled clusters)",
    env=env, public_files=sorted([w for w in written if w]),
    guardrail="aggregate-only: no sequences, no per-row predictions, no embeddings, no cluster manifests",
    claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim")
json.dump(man, open(os.path.join(PUB, "run_manifest.json"), "w"), indent=2)


def get(rep, model, met, thr, method="mmseqs"):
    for r in rows:
        if (r["representation"] == rep and r["model"] == model and r["metric"] == met
                and r["threshold_label"] == thr and r["method"] == method):
            return r
    return None


L = ["# P-SIGNAL-006 — Leakage Audit (aggregate-only)", "",
     "Dataset sha256 `%s…`, N=2959 (269 pos / 2690 neg)." % man["dataset_sha256"][:16],
     "Condition **A** = random StratifiedKFold; **B** = identity-controlled StratifiedGroupKFold "
     "(mmseqs clusters = headline). Δ = B−A; CI = paired bootstrap 95%% (n_boot=2000, seeds=5).", "",
     "## Headline RandomForest, mmseqs thr=0.6", "",
     "| pillar | metric | A | B | Δ (B−A) | 95% CI | CI excl 0 |",
     "|---|---|---|---|---|---|---|"]
LBL = {"physchem": "P1 physchem", "esm2_35m": "P2 ESM-35M", "esm2_150m": "P3 ESM-150M",
       "esm2_650m": "P4 ESM-650M"}
for rep in ["physchem", "esm2_35m", "esm2_150m", "esm2_650m"]:
    for met in ["roc_auc", "pr_auc", "mcc"]:
        r = get(rep, "rf", met, "0.6")
        if r:
            L.append("| %s | %s | %s | %s | %s | [%s, %s] | %s |" % (LBL[rep], met,
                r["A_mean"], r["B_mean"], r["delta_point"], r["delta_ci_lo"], r["delta_ci_hi"],
                r["ci_excludes_zero"]))
cf = os.path.join(PUB, "composition_length_confound.csv")
if os.path.exists(cf):
    L += ["", "## Composition / length confound (P2/P3)", ""]
    cr = read_csv_rows(cf)
    if cr:
        hdr = list(cr[0].keys())
        L.append("| " + " | ".join(hdr) + " |")
        L.append("|" + "|".join(["---"] * len(hdr)) + "|")
        for r in cr:
            L.append("| " + " | ".join(str(r[h]) for h in hdr) + " |")
L += ["", "## Files", ""] + ["- `%s`" % w for w in sorted([w for w in written if w])]
L += ["- `run_manifest.json`", "", "_Aggregate-only: no sequences, per-row predictions, "
      "embeddings, or cluster manifests. Computational evaluation only; no wet-lab/clinical claim._"]
open(os.path.join(PUB, "SUMMARY.md"), "w").write("\n".join(L) + "\n")

print("[aggregate] wrote %d files to %s" % (len([w for w in written if w]) + 2, PUB))
for w in sorted([w for w in written if w]) + ["run_manifest.json", "SUMMARY.md"]:
    print("   ", w)
