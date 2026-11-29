#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

MODEL=${MODEL:-tiiuae/Falcon-H1-7B-Instruct}
MODEL_REVISION=${MODEL_REVISION:-41e72f27effbab80cd45b6e884688452253a3686}
GPUS=${GPUS:-0}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-3}
PYTHON_BIN=${PYTHON_BIN:-python}
OUT=${OUT:-../../runs/rebuttal-sec44-falcon-sweep/stage2-final}
vectors=${FALCON_VECTORS:-"$OUT/vectors"}
dry=()
for arg in "$@"; do
  case "$arg" in
    --resume) ;;
    --dry-run) dry=(--dry-run) ;;
    *) printf 'Unexpected argument: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

if (("${#dry[@]}" == 0)); then
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
  if [[ -z ${FALCON_VECTORS:-} ]]; then
    : "${FALCON_DONORS:?Set FALCON_VECTORS or FALCON_DONORS}"
  fi
  "$PYTHON_BIN" -B preflight_falcon.py --model "$MODEL" --revision "$MODEL_REVISION" --output "$OUT/model.json"
  if [[ -n ${FALCON_VECTORS:-} ]]; then
    "$PYTHON_BIN" -B extract_falcon_vectors.py --preflight "$OUT/model.json" --verify-vectors "$vectors"
  else
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$PYTHON_BIN" -B -u extract_falcon_vectors.py \
      --preflight "$OUT/model.json" --donors "$FALCON_DONORS" --output "$vectors" --resume
  fi
fi

for entry in "mixed indep16_and_beta_k1" "mixed headtohead" "falcon_hys ablations_k5" \
             "falcon_hys heldout32_hys_lattice" "falcon_caa heldout32_caa_lattice"; do
  read -r runner name <<< "$entry"
  job=job2_falcon_$name
  "$PYTHON_BIN" -B -u run_falcon.py "$runner" --job "jobs/$job.json" --output "$OUT/$job" \
    --gpus "$GPUS" --workers-per-gpu "$WORKERS_PER_GPU" --preflight "$OUT/model.json" \
    --vectors "$vectors" --resume "${dry[@]}"
done
