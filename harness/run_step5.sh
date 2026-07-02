#!/usr/bin/env bash
# STEP 5 — ESM-2 honest-eval: esm2_35m and esm2_150m on align clusters thr 0.4 and 0.6.
# Full settings (--seeds 5 --n-boot 2000). Aggregate-only CSV outputs in results/.
# Embeddings are row-aligned private .npy (kept out of git).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CSV=data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv

for rep in esm2_35m esm2_150m; do
  if [ "$rep" = esm2_35m ]; then
    EMB=private_embeddings/esm2_t12_35m.npy
  else
    EMB=private_embeddings/esm2_t30_150m.npy
  fi
  for thr in 0.4 0.6; do
    echo "===== $rep align thr $thr START $(date +%H:%M:%S) ====="
    $PY honest_eval.py --data "$CSV" --representation "$rep" --embeddings "$EMB" \
        --clusters results/clusters_align_thr${thr}.tsv --threshold-label "$thr" \
        --seeds 5 --n-boot 2000 --out results/eval_${rep}_align_thr${thr}.csv
    echo "===== $rep align thr $thr DONE $(date +%H:%M:%S) ====="
  done
done
echo ALL_STEP5_DONE
