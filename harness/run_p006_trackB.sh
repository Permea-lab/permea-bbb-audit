#!/usr/bin/env bash
# TRACK B (GPU stretch) — 650M embed+eval, extra seeds (20), threshold 0.5 fill.
# 650M embedding matrix stays PRIVATE on the server; only aggregate eval CSVs go public.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CSV=data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$HF_HOME" results logs private_embeddings
E650=private_embeddings/esm2_t33_650m.npy

echo "===== B1 embed 650M START $(date) ====="
if [ ! -f "$E650" ]; then
  $PY embed_esm2.py --data "$CSV" --model esm2_650m --out "$E650" --batch-size 16 \
    || { echo "FAIL embed 650M"; exit 8; }
fi
echo "===== B1 embed 650M DONE $(date) ====="

echo "===== B2 honest_eval 650M mmseqs 0.4/0.6/0.7 ====="
for thr in 0.4 0.6 0.7; do
  $PY honest_eval.py --data "$CSV" --representation esm2_650m --embeddings "$E650" \
     --clusters results/clusters_thr${thr}.tsv --threshold-label "$thr" --seeds 5 --n-boot 2000 \
     --out results/p006_eval_esm2_650m_mmseqs_thr${thr}.csv || echo "warn 650m thr$thr"
done

emb_for() { case "$1" in
  physchem) echo "";;
  esm2_35m) echo "--embeddings private_embeddings/esm2_t12_35m.npy";;
  esm2_150m) echo "--embeddings private_embeddings/esm2_t30_150m.npy";;
  esm2_650m) echo "--embeddings $E650";;
 esac; }

echo "===== B3 extra seeds=20 (Cond-B stability), mmseqs thr0.6 ====="
for rep in physchem esm2_35m esm2_150m esm2_650m; do
  $PY honest_eval.py --data "$CSV" --representation $rep $(emb_for $rep) \
     --clusters results/clusters_thr0.6.tsv --threshold-label 0.6 --seeds 20 --n-boot 0 \
     --out results/p006_eval_${rep}_mmseqs_thr0.6_seeds20.csv || echo "warn seeds20 $rep"
done

echo "===== B4 threshold-sweep fill thr0.5 mmseqs (CIs) ====="
for rep in physchem esm2_35m esm2_150m esm2_650m; do
  $PY honest_eval.py --data "$CSV" --representation $rep $(emb_for $rep) \
     --clusters results/clusters_thr0.5.tsv --threshold-label 0.5 --seeds 5 --n-boot 2000 \
     --out results/p006_eval_${rep}_mmseqs_thr0.5.csv || echo "warn thr0.5 $rep"
done

echo "===== B5 re-aggregate (include 650m + seed20 + thr0.5) ====="
$PY aggregate_p006.py || echo "warn aggregate"
echo TRACKB_DONE
