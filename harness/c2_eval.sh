#!/bin/bash
# C2 CPU phase: re-run the model-matched comparison on the alternative-readout embeddings
# under cluster-bootstrap CIs. NO GPU lock needed (pure CPU) — runs after embeddings exist.
# Tests whether "ESM-2 no meaningful advantage" survives max/cls readouts (the claim currently
# rests on mean-pooled embeddings). Composition residual = ESM-minus-20dim-composition (the §5.2
# model-matched baseline); honest_eval = ESM B vs A point estimates + paired-delta CIs.
# IDEMPOTENT: each step is skipped if its output CSV already exists (safe to re-run).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CSV=data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv
SCRATCH=${SCRATCH:-$(mktemp -d)}
mkdir -p "$SCRATCH"
echo "=== C2 eval phase START $(date) ==="
for ro in max cls; do
  E35=private_embeddings/esm2_t12_35m_${ro}.npy
  E150=private_embeddings/esm2_t30_150m_${ro}.npy
  echo "##### readout=$ro #####"
  # (1) ESM-minus-composition paired residual + cluster-bootstrap CI (mmseqs thr0.6). PUB->scratch.
  if [ ! -f "results/c2_${ro}_compresid_clusterboot.csv" ]; then
    C2_PUB="$SCRATCH" C2_E35="$E35" C2_E150="$E150" \
      C2_OUT_NAME="composition_rf_condB_${ro}.csv" \
      $PY composition_rf_condB.py
    cp "$SCRATCH/composition_rf_condB_${ro}.csv" "results/c2_${ro}_compresid_clusterboot.csv"
  else
    echo "  [skip] results/c2_${ro}_compresid_clusterboot.csv exists"
  fi
  # (2) ESM B-vs-A point estimates + paired-delta CIs, both cluster methods.
  for clu in clusters_thr0.6 clusters_align_thr0.6; do
    for pair in "esm2_35m $E35" "esm2_150m $E150"; do
      set -- $pair; rep=$1; emb=$2
      out="results/c2_${ro}_${rep}_${clu}_clusterboot.csv"
      if [ ! -f "$out" ]; then
        echo "  >>> honest_eval $ro $rep $clu"
        $PY honest_eval.py --data "$CSV" --representation "$rep" --embeddings "$emb" \
            --clusters results/${clu}.tsv --threshold-label 0.6 --seeds 5 --n-boot 2000 --out "$out"
      else
        echo "  [skip] $out exists"
      fi
    done
  done
done
echo "=== C2 eval phase DONE $(date) ==="
ls -la results/c2_*.csv
