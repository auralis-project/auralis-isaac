#!/usr/bin/env bash
# Independent, seeded Isaac Lab rollouts, one process per GPU.
set -eu
: "${GPUS:?Set GPUS to a comma-separated list of available CUDA device indices}"
PYTHON=${LAB_PYTHON:-runs/deps/IsaacLab/.venv/bin/python}
OUT=${OUT:-runs/rollouts}
mkdir -p "$OUT"
sync_dir=$(mktemp -d)
trap 'rm -f "$sync_dir/start"; rmdir "$sync_dir"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
IFS=, read -ra cards <<< "$GPUS"
pids=()
rank=0
for card in "${cards[@]}"; do
    CUDA_VISIBLE_DEVICES="$card" "$PYTHON" -u -m auralis_isaac.g1 \
        "${FIELD:-runs/hoa/field.npz}" "${DEVICE_IR:-runs/g1-bem.sofa}" --usd runs/g1/robot.usd \
        --num-envs "${ENVS:-2048}" --steps "${STEPS:-50}" --seed "$((42+rank))" \
        --sync "$sync_dir/start" --rank "$rank" --world-size "${#cards[@]}" \
        --record "$OUT/g1-$rank.wav" "$@" >"$OUT/g1-$rank.log" 2>&1 &
    pids+=("$!")
    rank=$((rank+1))
done
status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        grep '^RESULT' "$OUT/g1-$i.log" || status=1
    else
        tail -20 "$OUT/g1-$i.log" >&2
        status=1
    fi
done
exit "$status"
