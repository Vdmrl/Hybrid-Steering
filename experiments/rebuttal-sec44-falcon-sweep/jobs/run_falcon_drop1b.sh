#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

MODEL=${MODEL:-tiiuae/Falcon-H1-7B-Instruct}
GPUS=${GPUS:-0}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-3}
PYTHON_BIN=${PYTHON_BIN:-python}
OUT=${OUT:-../../runs/rebuttal-sec44-falcon-sweep/stage1b}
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
  revision=()
  if [[ -n ${MODEL_REVISION:-} ]]; then
    revision=(--revision "$MODEL_REVISION")
  fi
  "$PYTHON_BIN" -B preflight_falcon.py --model "$MODEL" "${revision[@]}" --output "$OUT/model.json"
  if [[ -z ${FALCON_VECTORS:-} ]]; then
    : "${FALCON_DONORS:?Set FALCON_VECTORS or FALCON_DONORS}"
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$PYTHON_BIN" -B -u extract_falcon_vectors.py \
      --preflight "$OUT/model.json" --donors "$FALCON_DONORS" --output "$vectors" --resume
  else
    "$PYTHON_BIN" -B extract_falcon_vectors.py --preflight "$OUT/model.json" --verify-vectors "$vectors"
  fi
fi

for entry in "falcon_hys job1b_falcon_baselines" "mixed job1b_falcon_numbered_and_leak" \
             "mixed job1b_falcon_probabilistic_refine" "mixed job1b_falcon_theistic_refine"; do
  read -r runner job <<< "$entry"
  "$PYTHON_BIN" -B -u run_falcon.py "$runner" --job "jobs/$job.json" --output "$OUT/$job" \
    --gpus "$GPUS" --workers-per-gpu "$WORKERS_PER_GPU" --preflight "$OUT/model.json" \
    --vectors "$vectors" --resume "${dry[@]}"
done
