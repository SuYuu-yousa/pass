#!/bin/bash
# Multi-seed verification for Map B random start (BR7)
# Runs ACAC baseline and PASS subtask with seeds 0,1,2
#
# Usage:
#   bash run_multiseed_BR7.sh           # run all 6 experiments sequentially
#   bash run_multiseed_BR7.sh acac 1    # run only ACAC seed=1
#   bash run_multiseed_BR7.sh pass 2    # run only PASS seed=2
#
# Each run: 3 agent, Map B 7x7, task6, rand_start, 100K episodes
# Estimated time per run: ~8-10 hours on single 3090

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

METHOD=${1:-"all"}   # "acac", "pass", or "all"
SEED=${2:-"all"}     # 0, 1, 2, or "all"

if [ "$SEED" = "all" ]; then
    SEEDS=(0 1 2)
else
    SEEDS=($SEED)
fi

# ---- ACAC baseline ----
run_acac() {
    local s=$1
    echo "============================================"
    echo "  ACAC BR7 seed=$s  ($(date))"
    echo "============================================"
    python run_original_acac_BR7.py --seed $s 2>&1 | tee "../logs/acac_BR7_3a_s${s}.log"
}

# ---- PASS subtask ----
run_pass() {
    local s=$1
    echo "============================================"
    echo "  PASS subtask BR7 seed=$s  ($(date))"
    echo "============================================"
    python pass_main.py \
        --config params/v3_acac_params_BR7_subtask.json \
        --seed $s \
        --save_dir "pass_ovcBR7_3a_subtask_s${s}" \
        2>&1 | tee "../logs/pass_BR7_3a_subtask_s${s}.log"
}

# ---- Main ----
for s in "${SEEDS[@]}"; do
    if [ "$METHOD" = "acac" ] || [ "$METHOD" = "all" ]; then
        run_acac $s
    fi
    if [ "$METHOD" = "pass" ] || [ "$METHOD" = "all" ]; then
        run_pass $s
    fi
done

echo ""
echo "All runs completed at $(date)"
