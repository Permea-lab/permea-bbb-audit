#!/bin/bash
# C2 GPU phase ONLY: generate alternative-readout (max, cls) ESM-2 embeddings for 35M and 150M.
# Run THIS under run_guarded.sh so the GPU lock is held only for the (short) embedding work.
# Reuses cached weights: caller sets HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} (35M+150M cached there).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CSV=data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv
echo "=== C2 embed phase START $(date) | HF_HOME=$HF_HOME ==="
for ro in max cls; do
  $PY embed_esm2.py --data "$CSV" --model esm2_35m  --readout "$ro" \
      --out private_embeddings/esm2_t12_35m_${ro}.npy
  $PY embed_esm2.py --data "$CSV" --model esm2_150m --readout "$ro" \
      --out private_embeddings/esm2_t30_150m_${ro}.npy
done
echo "=== C2 embed phase DONE $(date) ==="
ls -la private_embeddings/esm2_t12_35m_max.npy private_embeddings/esm2_t12_35m_cls.npy \
       private_embeddings/esm2_t30_150m_max.npy private_embeddings/esm2_t30_150m_cls.npy
