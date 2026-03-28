#!/bin/bash
# PASS v3 Experiment Batch Runner
# Runs 4 experiments in parallel on a single GPU:
#   1. Easy (2a, task3) - no subtask (ACAC baseline)
#   2. Easy (2a, task3) - with subtask
#   3. Hard (3a, task6) - no subtask (ACAC baseline)
#   4. Hard (3a, task6) - with subtask

set -e

SCRIPT_DIR="$(dirname "$0")"
PASS_DIR="$(dirname "$SCRIPT_DIR")"

export CUDA_VISIBLE_DEVICES=0

echo "============================================================"
echo "PASS v3 Experiments - $(date)"
echo "============================================================"

# Create output directories
mkdir -p "$PASS_DIR/../acac/data/performance"
mkdir -p "$PASS_DIR/../acac/data/policy_nns"

# Function to run a PASS experiment
run_pass() {
    local config="$1"
    local name="$2"
    local logfile="$PASS_DIR/logs/${name}.log"
    mkdir -p "$PASS_DIR/logs"

    # Create required dirs
    local save_dir=$(python3 -c "import json; c=json.load(open('$config')); print(f'pass_{c[\"env_name\"]}_s0')")
    mkdir -p "$PASS_DIR/../acac/data/performance/${save_dir}/ckpt"
    mkdir -p "$PASS_DIR/../acac/data/policy_nns/${save_dir}"

    echo "  Starting: $name -> $logfile"
    python3 "$SCRIPT_DIR/pass_main.py" --config "$config" > "$logfile" 2>&1 &
    echo $!
}

# Launch all 4 experiments
echo ""
echo "Launching experiments..."

PID1=$(run_pass "$SCRIPT_DIR/params/v3_easy_2a_no_subtask.json" "v3_easy_nosubtask")
PID2=$(run_pass "$SCRIPT_DIR/params/v3_easy_2a_subtask.json" "v3_easy_subtask")
PID3=$(run_pass "$SCRIPT_DIR/params/v3_hard_3a_no_subtask.json" "v3_hard_nosubtask")
PID4=$(run_pass "$SCRIPT_DIR/params/v3_hard_3a_subtask.json" "v3_hard_subtask")

echo ""
echo "All experiments launched:"
echo "  PID $PID1: Easy no-subtask"
echo "  PID $PID2: Easy subtask"
echo "  PID $PID3: Hard no-subtask"
echo "  PID $PID4: Hard subtask"
echo ""
echo "Monitor with: tail -f pass/logs/v3_*.log"
echo "Check GPU:    nvidia-smi"
echo ""

# Wait for all
wait $PID1 $PID2 $PID3 $PID4
echo "All experiments completed - $(date)"
