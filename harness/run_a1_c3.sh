#!/bin/bash
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CSV=data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv
echo "=== START $(date) ==="
echo "### TODO2a condB_ci"
$PY condB_ci.py "$CSV" results/a1_condB_ci_clusterboot.csv
echo "### TODO2b composition_rf_condB (PUB->local scratch)"
$PY composition_rf_condB.py
echo "### TODO2c headline paired-delta CIs"
for clu in clusters_thr0.6 clusters_align_thr0.6; do
  for rep in physchem esm2_35m esm2_150m; do
    emb=""
    [ "$rep" = esm2_35m ]  && emb="--embeddings private_embeddings/esm2_t12_35m.npy"
    [ "$rep" = esm2_150m ] && emb="--embeddings private_embeddings/esm2_t30_150m.npy"
    echo ">>> $rep $clu"
    $PY honest_eval.py --data "$CSV" --representation $rep $emb \
      --clusters results/${clu}.tsv --threshold-label 0.6 --seeds 5 --n-boot 2000 \
      --out results/a1_${rep}_${clu}_clusterboot.csv
  done
done
echo "### TODO3 C3 enrichment_condB"
$PY enrichment_condB.py "$CSV" results/c3_enrichment_condB.csv results/clusters_thr0.6.tsv
echo "=== DONE $(date) ==="
