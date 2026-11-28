#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

MODEL=${MODEL:-tiiuae/Falcon-H1-7B-Instruct}
GPUS=${GPUS:-0,1}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}
PYTHON_BIN=${PYTHON_BIN:-python}
OUT=${OUT:-../../runs/rebuttal-sec44-falcon-sweep/stage1}
resume=()
dry=()
for arg in "$@"; do
  case "$arg" in
    --resume) resume=(--resume) ;;
    --dry-run) dry=(--dry-run) ;;
    *) printf 'Unexpected argument: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

if ((${#dry[@]} == 0)); then
  : "${FALCON_DONORS:?Set FALCON_DONORS to the exact Section 4.4 donor bank directory}"
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
  "$PYTHON_BIN" -B extract_falcon_vectors.py --donors "$FALCON_DONORS" --verify-donors
  revision=()
  if [[ -n ${MODEL_REVISION:-} ]]; then
    revision=(--revision "$MODEL_REVISION")
  fi
  "$PYTHON_BIN" -B preflight_falcon.py --model "$MODEL" "${revision[@]}" --output "$OUT/model.json"
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$PYTHON_BIN" -B -u extract_falcon_vectors.py \
    --preflight "$OUT/model.json" --donors "$FALCON_DONORS" --output "$OUT/vectors" "${resume[@]}"
fi

for entry in "falcon_hys job1_falcon_hys_sweep" "falcon_caa job2_falcon_caa_sweep"; do
  read -r runner job <<< "$entry"
  "$PYTHON_BIN" -B -u run_falcon.py "$runner" --job "jobs/$job.json" --output "$OUT/$job" \
    --gpus "$GPUS" --workers-per-gpu "$WORKERS_PER_GPU" --preflight "$OUT/model.json" \
    --vectors "$OUT/vectors" "${resume[@]}" "${dry[@]}"
done
