#!/usr/bin/env python3
"""make_figures.py — Paper 1 figures from committed AGGREGATE artifacts only (no sequences,
no per-row data). Reads aggregate CSVs from results/ and saves PNG + SVG to figures/.

F1 (A_vs_B_drop):       Condition A vs B, RF, PR-AUC + MCC, per representation, with delta-CI sig.
F2 (singleton_decomp):  A-r2.1 leakage decomposition — Delta(A-B) ROC-AUC on singleton vs
                        non-singleton members, per representation (mmseqs + align).
F3 (esm_vs_composition):ESM-minus-composition residual (Condition B, cluster-boot CI) across
                        readouts mean/max/cls — shows no advantage at any readout."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Resolve paths relative to the repo root (parent of figures/), so the script
# works from any CWD: aggregate inputs live in results/, outputs in figures/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
REP_LABEL = {"physchem": "physchem (5d)", "esm2_35m": "ESM-2 35M", "esm2_150m": "ESM-2 150M",
             "composition_20d": "composition (20d)"}
C_A, C_B = "#9ecae1", "#08519c"


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    # leave headroom so the 2-line suptitle clears the per-panel titles
    fig.subplots_adjust(top=0.78, bottom=0.20, wspace=0.18)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print("  wrote", os.path.join(OUT, name + ".{png,svg}"))


# ---------- F1: Condition A vs B drop (RF), PR-AUC + MCC ----------
def fig1():
    reps = ["physchem", "esm2_35m", "esm2_150m"]
    files = {r: f"{RES}/a1_{r}_clusters_thr0.6_clusterboot.csv" for r in reps}
    data = {r: {row["metric"]: row for row in load(files[r]) if row["model"] == "rf"} for r in reps}
    metrics = [("pr_auc", "PR-AUC"), ("mcc", "MCC")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    x = np.arange(len(reps)); w = 0.38
    for ax, (mk, mlabel) in zip(axes, metrics):
        A = [float(data[r][mk]["A_mean"]) for r in reps]
        B = [float(data[r][mk]["B_mean"]) for r in reps]
        ax.bar(x - w/2, A, w, label="A: random CV", color=C_A)
        ax.bar(x + w/2, B, w, label="B: identity-controlled", color=C_B)
        for i, r in enumerate(reps):
            row = data[r][mk]
            sig = str(row["ci_excludes_zero"]).lower() == "true"
            d = float(row["delta_point"])
            ax.annotate(f"Δ={d:+.3f}{'*' if sig else ''}", (x[i], max(A[i], B[i])),
                        textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8,
                        color="#252525" if sig else "#888")
        ax.set_xticks(x); ax.set_xticklabels([REP_LABEL[r] for r in reps], rotation=15, fontsize=8)
        ax.set_title(f"{mlabel}  (RF, mmseqs thr 0.6)", fontsize=10)
        ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("score"); axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Condition A (random) vs B (identity-controlled) — RandomForest\n"
                 "* = Δ(B−A) 95% cluster-bootstrap CI excludes 0", fontsize=10)
    save(fig, "F1_A_vs_B_drop")


# ---------- F2: singleton vs non-singleton leakage decomposition ----------
def fig2():
    rows = load(f"{RES}/a_r2_1_nonsingleton_contribution.csv")
    reps = ["physchem", "esm2_35m", "esm2_150m"]
    methods = [("mmseqs_thr0.6", "MMseqs2 thr 0.6"), ("align_thr0.6", "alignment thr 0.6")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    x = np.arange(len(reps)); w = 0.38
    for ax, (cm, clabel) in zip(axes, methods):
        def delta(rep, subset):
            r = next(d for d in rows if d["cluster_method"] == cm and d["representation"] == rep
                     and d["model"] == "rf" and d["metric"] == "roc_auc" and d["subset"] == subset)
            return float(r["delta_A_minus_B"])
        sing = [delta(r, "singleton") for r in reps]
        nons = [delta(r, "nonsingleton") for r in reps]
        ax.bar(x - w/2, sing, w, label="singleton members", color=C_A)
        ax.bar(x + w/2, nons, w, label="non-singleton members", color=C_B)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([REP_LABEL[r] for r in reps], rotation=15, fontsize=8)
        ax.set_title(clabel, fontsize=10); ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ROC-AUC  Δ(A − B)\n(random-CV optimism)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Leakage optimism concentrates in the non-singleton cluster minority (A-r2.1)\n"
                 "Δ(A−B) ≈ 0 on singletons, large & positive on non-singletons", fontsize=10)
    save(fig, "F2_singleton_decomposition")


# ---------- F3: ESM minus composition across readouts ----------
def fig3():
    sources = {"mean": f"{RES}/a1_p2_clusterboot/composition_rf_condB.csv",
               "max": f"{RES}/c2_max_compresid_clusterboot.csv",
               "cls": f"{RES}/c2_cls_compresid_clusterboot.csv"}
    readouts = ["mean", "max", "cls"]
    data = {ro: {row["metric"]: row for row in load(p)} for ro, p in sources.items()}
    esms = [("esm35", "ESM-2 35M"), ("esm150", "ESM-2 150M")]
    metrics = [("pr_auc", "PR-AUC"), ("mcc", "MCC")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    x = np.arange(len(readouts)); w = 0.38
    colors = {"esm35": "#fdae6b", "esm150": "#e6550d"}
    for ax, (mk, mlabel) in zip(axes, metrics):
        for j, (e, elabel) in enumerate(esms):
            pts, los, his = [], [], []
            for ro in readouts:
                row = data[ro][mk]
                d = float(row[f"{e}_minus_comp_delta"])
                lo = float(row[f"{e}_ci_lo"]); hi = float(row[f"{e}_ci_hi"])
                pts.append(d); los.append(d - lo); his.append(hi - d)
            ax.bar(x + (j - 0.5) * w, pts, w, label=elabel, color=colors[e])
            ax.errorbar(x + (j - 0.5) * w, pts, yerr=[los, his], fmt="none",
                        ecolor="k", elinewidth=1, capsize=3)
        ax.axhline(0, color="k", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([f"{r}-pool" if r != "cls" else "cls" for r in readouts])
        ax.set_title(f"{mlabel}  (Condition B, mmseqs 0.6)", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ESM-2  −  20-dim composition\n(Δ, 95% cluster-bootstrap CI)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("ESM-2 has no advantage over 20-dim composition at any readout\n"
                 "(Δ ≤ 0 across mean / max / cls; never above composition)", fontsize=10)
    save(fig, "F3_esm_vs_composition")


if __name__ == "__main__":
    print("[figures] writing to", OUT)
    fig1(); fig2(); fig3()
    print("[done] 3 figures (PNG+SVG)")
