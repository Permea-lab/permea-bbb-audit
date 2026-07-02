#!/usr/bin/env bash
# TRACK A (CPU) — §5 numbers: A-vs-B + paired bootstrap CIs, physchem/35m/150m,
# mmseqs (headline) + physchem-align (for mmseqs-vs-align contrast), thr 0.4/0.6/0.7.
# Reuses cached embeddings (no re-embed). Aggregate-only public outputs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CSV=data/raw/legacy_bbb_dataset_with_features_rerun_ready.csv
mkdir -p results logs

run() { # rep emb method thr
  local rep="$1" emb="$2" method="$3" thr="$4" clu out embarg
  if [ "$method" = mmseqs ]; then clu="results/clusters_thr${thr}.tsv"; else clu="results/clusters_align_thr${thr}.tsv"; fi
  out="results/p006_eval_${rep}_${method}_thr${thr}.csv"
  embarg=""; [ -n "$emb" ] && embarg="--embeddings $emb"
  echo "===== $rep $method thr$thr START $(date +%H:%M:%S) ====="
  $PY honest_eval.py --data "$CSV" --representation "$rep" $embarg \
      --clusters "$clu" --threshold-label "$thr" --seeds 5 --n-boot 2000 --out "$out" \
      || { echo "FAIL $rep $method $thr"; exit 7; }
}

for thr in 0.4 0.6 0.7; do run physchem "" mmseqs $thr; done
for thr in 0.4 0.6 0.7; do run physchem "" align  $thr; done
for thr in 0.4 0.6 0.7; do run esm2_35m  private_embeddings/esm2_t12_35m.npy  mmseqs $thr; done
for thr in 0.4 0.6 0.7; do run esm2_150m private_embeddings/esm2_t30_150m.npy mmseqs $thr; done

echo "===== confound_probe (composition/length) ====="
$PY confound_probe.py --data "$CSV" --out results/p006_confound_probe.csv --seeds 5 || exit 7
echo "===== condB_ci (A3 standalone Cond-B CIs) ====="
$PY condB_ci.py "$CSV" results/p006_condB_ci.csv || exit 7
echo "===== aggregate -> public dir ====="
$PY aggregate_p006.py || exit 7
echo TRACKA_DONE
