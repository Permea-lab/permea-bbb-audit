"""Regenerate the paper figures from aggregate audit results.

Produces the three main figures of the construct-validity audit, reading only
aggregate metrics + confidence intervals from ``results/`` (no row-level data):

  Figure 1 — Condition A vs B performance drop
      Leakage effect: metric under the leaky split (Condition A) vs the
      identity-controlled split (Condition B), with cluster-bootstrap CIs.

  Figure 2 — Singleton / non-singleton decomposition
      Decomposes the Condition-B performance into singleton clusters vs
      non-singleton clusters to show where apparent signal concentrates.

  Figure 3 — ESM-2 vs composition (representation inflation)
      Frozen ESM-2 embeddings vs the 20-dim amino-acid composition baseline,
      isolating how much headline performance is representation-driven.

Usage (target CLI, wired after harness port):
    python figures/make_figures.py --results results/ --out figures/

TODO: port the actual plotting implementation from the internal experiment
tree (.). Steps to implement:
  1. Load aggregate CSVs (metrics + CIs + manifest) from --results.
  2. Render Figure 1 (A/B drop), Figure 2 (singleton decomposition),
     Figure 3 (ESM vs composition).
  3. Write vector + raster outputs into --out.
"""

if __name__ == "__main__":
    raise NotImplementedError(
        "figures/make_figures.py is a scaffold placeholder; the plotting logic "
        "is ported from the internal experiment tree after release review."
    )
