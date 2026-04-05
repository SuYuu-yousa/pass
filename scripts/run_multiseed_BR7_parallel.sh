#!/bin/bash
# Parallel multi-seed verification for Map B random start (BR7)
# Runs ACAC and PASS with seeds 0,1,2 on different GPUs
#
# Usage:
#   bash run_multiseed_BR7_parallel.sh
#
# Assumes 4x 3090 GPUs (adjust CUDA_VISIBLE_DEVICES as needed)
# Each run uses 1 GPU. 6 runs total, 4 GPUs → 2 rounds.
#
# Round 1 (4 parallel): ACAC s0, ACAC s1, ACAC s2, PASS s0
# Round 2 (2 parallel): PASS s1, PASS s2

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p ../logs

echo "=== Round 1: 4 runs in parallel ($(date)) ==="

CUDA_VISIBLE_DEVICES=0 python run_original_acac_BR7.py --seed 0 \
    2>&1 | tee ../logs/acac_BR7_3a_s0.log &
PID1=$!

CUDA_VISIBLE_DEVICES=1 python run_original_acac_BR7.py --seed 1 \
    2>&1 | tee ../logs/acac_BR7_3a_s1.log &
PID2=$!

CUDA_VISIBLE_DEVICES=2 python run_original_acac_BR7.py --seed 2 \
    2>&1 | tee ../logs/acac_BR7_3a_s2.log &
PID3=$!

CUDA_VISIBLE_DEVICES=3 python pass_main.py \
    --config params/v3_acac_params_BR7_subtask.json \
    --seed 0 --save_dir pass_ovcBR7_3a_subtask_s0 \
    2>&1 | tee ../logs/pass_BR7_3a_subtask_s0.log &
PID4=$!

echo "Waiting for Round 1 (PIDs: $PID1 $PID2 $PID3 $PID4)..."
wait $PID1 $PID2 $PID3 $PID4
echo "=== Round 1 done ($(date)) ==="

echo "=== Round 2: 2 runs in parallel ($(date)) ==="

CUDA_VISIBLE_DEVICES=0 python pass_main.py \
    --config params/v3_acac_params_BR7_subtask.json \
    --seed 1 --save_dir pass_ovcBR7_3a_subtask_s1 \
    2>&1 | tee ../logs/pass_BR7_3a_subtask_s1.log &
PID5=$!

CUDA_VISIBLE_DEVICES=1 python pass_main.py \
    --config params/v3_acac_params_BR7_subtask.json \
    --seed 2 --save_dir pass_ovcBR7_3a_subtask_s2 \
    2>&1 | tee ../logs/pass_BR7_3a_subtask_s2.log &
PID6=$!

echo "Waiting for Round 2 (PIDs: $PID5 $PID6)..."
wait $PID5 $PID6
echo "=== Round 2 done ($(date)) ==="

echo ""
echo "All 6 runs completed at $(date)"
echo "Logs in: ../logs/acac_BR7_3a_s{0,1,2}.log, ../logs/pass_BR7_3a_subtask_s{0,1,2}.log"
