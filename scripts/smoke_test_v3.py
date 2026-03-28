#!/usr/bin/env python3
"""PASS v3 Smoke Test: Verify subtask-hint pipeline works end-to-end."""

import sys
import os
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'M3HF'))

import numpy as np
import torch
import random


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


TASKLIST = [
    "tomato salad", "lettuce salad", "onion salad",
    "lettuce-tomato salad", "onion-tomato salad",
    "lettuce-onion salad", "lettuce-onion-tomato salad",
]


def test_subtask_planner():
    """Test SubtaskPlanner standalone."""
    print("=" * 60)
    print("TEST 1: SubtaskPlanner")
    print("=" * 60)
    from pass_marl.smc.subtask_planner import SubtaskPlanner

    planner = SubtaskPlanner(task_name="lettuce-onion-tomato salad", n_action=14)
    print(f"  Ingredients: {planner.ingredients}")

    plans = planner.plan(env_state=None, n_agent=3)
    print(f"  Default plans (3 agents): {plans}")
    for aid, seq in plans.items():
        print(f"    Agent {aid}: {seq}")

    assert len(plans) == 3
    print("  PASS\n")


def test_v3_init():
    """Test PASS_ACAC v3 initialization."""
    print("=" * 60)
    print("TEST 2: PASS_ACAC v3 Init")
    print("=" * 60)
    from pass_marl.algs.pass_acac import PASS_ACAC
    from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1
    from pass_main import OvercookedMacEnvWrapper

    set_seed(42)
    base_env = Overcooked_MA_V1(
        grid_dim=[7, 7], map_type="A", n_agent=3,
        task=TASKLIST[6],
        rewardList={"subtask finished": 10, "correct delivery": 200,
                    "wrong delivery": -5, "step penalty": -0.1},
        debug=False,
    )
    env = OvercookedMacEnvWrapper(base_env)
    print(f"  obs_size={env.obs_size}, n_action={env.n_action}")

    config = {
        "env_terminate_step": 200, "n_env": 1, "n_agent": 3,
        "seed": 42, "device": "cpu", "total_epi": 200,
        "gamma": 0.99, "a_lr": 5e-4, "c_lr": 5e-4,
        "c_train_iteration": 1,
        "eps_start": 0.5, "eps_end": 0.01, "eps_stable_at": 100,
        "c_hys_start": 1.0, "c_hys_end": 1.0,
        "adv_hys_start": 1.0, "adv_hys_end": 1.0,
        "hys_stable_at": 100, "critic_hys": False, "adv_hys": False,
        "etrpy_w_start": 0.01, "etrpy_w_end": 0.001,
        "etrpy_w_stable_at": 100,
        "train_freq": 4, "c_target_update_freq": 50,
        "c_target_soft_update": True,
        "n_train_repeat": 2, "n_minibatch": 4, "tau": 0.01,
        "n_step_TD": 0, "TD_lambda": 0.0, "GAE_lambda": 0.95,
        "a_mlp_layer_size": [64, 32], "a_rnn_layer_size": 32,
        "c_mlp_layer_size": [64, 32], "c_rnn_layer_size": 32,
        "grad_clip_value": None, "grad_clip_norm": 10.0,
        "obs_last_action": False,
        "eval_policy": True, "eval_freq": 100, "eval_num_epi": 4,
        "sample_epi": False, "trace_len": 200,
        "time_emb": True, "time_emb_actor": True,
        "clip_ratio": 0.1, "parallel": True,
        "share_encoder": True, "use_attention": True,
        "cc_n_head": 2, "enc_n_head": 4, "n_layer": 1,
        "value_head": "concat", "time_emb_alg": "sinu",
        "time_emb_dim": 4, "state": None,
        "use_actor_ln": False, "duplicate": False,
        "max_checkpoint": 2, "vf_coef": 0.5,
        "use_popart": False, "wandb": False,
        "save_dir": "smoke_v3_test",
        "resume": False,
        # v3 params
        "subtask_enabled": True,
        "task_name": TASKLIST[6],
    }

    # Create output dirs (normally done by pass_main.py)
    from acac.acac_marl import PROJECT_DIR
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'performance',
                             config['save_dir'], 'ckpt'), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'policy_nns',
                             config['save_dir']), exist_ok=True)

    t0 = time.time()
    algo = PASS_ACAC(env, **config)
    init_time = time.time() - t0
    print(f"  Init time: {init_time:.2f}s")

    # Verify obs dims
    n_subtask_dims = env.n_agent + 1  # 3 + 1 = 4
    expected_actor_input = env.obs_size[0] + n_subtask_dims  # 32 + 4 = 36
    actual = algo.controller._get_actor_input_shape(0)
    print(f"  Expected actor input: {expected_actor_input}, actual: {actual}")
    assert actual == expected_actor_input, f"Mismatch: {actual} != {expected_actor_input}"

    print("  PASS\n")
    return algo


def test_v3_train(algo):
    """Test short training loop."""
    print("=" * 60)
    print("TEST 3: Short Training Loop")
    print("=" * 60)

    t0 = time.time()
    algo.learn()
    train_time = time.time() - t0
    print(f"  Training time: {train_time:.2f}s")

    n_eval = len(algo.eval_returns)
    print(f"  Eval returns logged: {n_eval}")
    if n_eval > 0:
        print(f"  Last eval return: {algo.eval_returns[-1]:.2f}")
    assert n_eval > 0, "No eval returns logged"
    print("  PASS\n")


def main():
    print("\n" + "=" * 60)
    print("PASS v3 SMOKE TEST")
    print("=" * 60 + "\n")

    set_seed(42)

    try:
        test_subtask_planner()
        algo = test_v3_init()
        test_v3_train(algo)
        print("=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)
    except Exception as e:
        print(f"\nFAILED: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
