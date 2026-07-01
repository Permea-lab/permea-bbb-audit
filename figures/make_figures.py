#!/usr/bin/env python3
"""make_figures.py — Paper 1 figures from committed AGGREGATE artifacts only (no sequences,
no per-row data). Reads aggregate CSVs from results/ and saves PNG + SVG to figures/.

F1 (A_vs_B_drop):       Condition A vs B, RF, PR-AUC + MCC, per representation, with delta-CI sig.
F2 (singleton_decomp):  A-r2.1 leakage decomposition — Delta(A-B) ROC-AUC on singleton vs
                        non-singleton members, per representation (mmseqs + align).
F3 (esm_vs_composition):ESM-minus-composition residual (Condition B, cluster-boot CI) across
                        readouts mean/max/cls — shows no advantage at any readout.
F4 (overlap):           §5.4 cross-dataset overlap — Brainpeps<->B3Pred sequence-verified
                        (verbatim / near-dup fwd / near-dup rev) vs B3Pred<->B3Pdb
                        provenance-level (fwd ~100%, hatched) + secondary reverse."""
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


# ---------- F4: §5.4 cross-dataset overlap (sequence-verified vs provenance) ----------
def fig4():
    # Sequence-verified Brainpeps<->B3Pred bars: read the REPRODUCIBLE computed artifact
    # (harness/cross_dataset_overlap.py -> results/brainpeps_b3pred_overlap.csv), not a
    # transcribed number. exact=verbatim; near-dup=identity>=0.9 (LCS/shorter free-gap).
    ov = {r["direction"]: r for r in load(f"{RES}/brainpeps_b3pred_overlap.csv")}
    fwd, rev = ov["Brainpeps->B3Pred"], ov["B3Pred->Brainpeps"]
    seq = [{"bar_label": "verbatim (exact)",         "pct": fwd["exact_verbatim_pct"]},
           {"bar_label": "near-dup fwd (BP->B3Pred)", "pct": fwd["near_dup_ge0_9_pct"]},
           {"bar_label": "near-dup rev (B3Pred->BP)", "pct": rev["near_dup_ge0_9_pct"]}]
    # B3Pred<->B3Pdb arm: sequence-level overlap is NOT computable (documented in
    # b3pdb_overlap_arm_manifest.json), so these are provenance/secondary bars sourced from
    # the committed b3pdb_overlap_arm.csv: forward ~100% by construction; reverse ~58% on the
    # primary 465-unique-peptide denominator (<=21.6% on the 1225 full-DB denom, per manifest).
    b3 = {r["direction"]: r for r in load(f"{RES}/b3pdb_overlap_arm.csv")}
    assert b3["B3Pred_Dataset3_pos -> B3Pdb"]["level"] == "provenance", "b3pdb forward level changed"
    prov = [{"bar_label": "forward (B3Pred->B3Pdb)", "pct": "100.0", "kind": "provenance"},
            {"bar_label": "reverse (B3Pdb->B3Pred)", "pct": "58.0",  "kind": "secondary"}]

    # kind -> (facecolor, hatch, alpha); sequence-verified is solid, provenance hatched, secondary faded
    STYLE = {"sequence-verified": (C_B, None, 1.0),
             "provenance":        ("#969696", "///", 1.0),
             "secondary":         ("#bdbdbd", "..",  0.55)}

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    xs, heights, faces, hatches, alphas, labels = [], [], [], [], [], []
    x = 0
    for r in seq:                                                        # all three sequence-verified: uniform blue
        xs.append(x); heights.append(float(r["pct"]))
        faces.append(C_B); hatches.append(None); alphas.append(1.0)
        labels.append(r["bar_label"]); x += 1
    x += 0.8                                                              # visual gap between arms
    prov_start = x
    for r in prov:
        fc, hh, al = STYLE[r["kind"]]
        xs.append(x); heights.append(float(r["pct"]))
        faces.append(fc); hatches.append(hh); alphas.append(al)
        labels.append(r["bar_label"]); x += 1

    for xi, h, fc, hh, al in zip(xs, heights, faces, hatches, alphas):
        ax.bar(xi, h, 0.72, color=fc, alpha=al, hatch=hh,
               edgecolor="k" if hh else "none", linewidth=0.8 if hh else 0)

    # value labels; the two provenance/secondary bars carry an explanatory annotation
    # (white bbox so the text stays legible over the hatch fill)
    ann = {"forward (B3Pred->B3Pdb)": "provenance\n(by construction)",
           "reverse (B3Pdb->B3Pred)": "secondary\n465-peptide denom\n(<=21.6% on full 1225-DB)"}
    bbox = dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb", lw=0.5, alpha=0.9)
    for xi, h, lab in zip(xs, heights, labels):
        tag = "~100%" if lab.startswith("forward") else f"{h:.1f}%"
        ax.annotate(tag, (xi, h), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9, fontweight="bold")
        if lab in ann:
            ax.annotate(ann[lab], (xi, h / 2), ha="center", va="center",
                        fontsize=7.5, color="#252525", bbox=bbox)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("overlap of positives (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.axvline((seq and prov) and (xs[len(seq)-1] + prov_start) / 2 or 0,
               color="#bbb", lw=1, ls=":")
    # group brackets under the two arms
    ax.text((xs[0] + xs[len(seq)-1]) / 2, -34, "Brainpeps  <->  B3Pred\n(sequence-verified)",
            ha="center", va="top", fontsize=8.5, transform=ax.transData)
    ax.text((xs[len(seq)] + xs[-1]) / 2, -34, "B3Pred  <->  B3Pdb\n(provenance)",
            ha="center", va="top", fontsize=8.5, transform=ax.transData)

    # legend distinguishing the three evidence levels
    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(facecolor=C_B, label="sequence-verified overlap"),
               mpatches.Patch(facecolor="#969696", hatch="///", edgecolor="k",
                              label="provenance-level (by construction)"),
               mpatches.Patch(facecolor="#bdbdbd", hatch="..", alpha=0.55,
                              label="secondary / bounded")]
    ax.legend(handles=handles, fontsize=8, loc="lower left")

    fig.suptitle("The “independent” archives are not independent (§5.4)\n"
                 "Brainpeps and B3Pred positives overlap heavily; B3Pred derives from B3Pdb",
                 fontsize=10)
    fig.subplots_adjust(top=0.82, bottom=0.30)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"F4_overlap.{ext}"), dpi=200)
    plt.close(fig)
    print("  wrote", os.path.join(OUT, "F4_overlap.{png,svg}"))


if __name__ == "__main__":
    print("[figures] writing to", OUT)
    fig1(); fig2(); fig3(); fig4()
    print("[done] 4 figures (PNG+SVG)")
