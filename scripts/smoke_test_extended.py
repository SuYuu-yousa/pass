#!/usr/bin/env python3
"""
Extended PASS Smoke Test: 200 episodes on CPU to verify convergence trend.
"""

import sys
import os
import time
import json
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'M3HF'))

import numpy as np
import torch
import random

from pass_marl.algs.pass_acac import PASS_ACAC
from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1
from pass_main import OvercookedMacEnvWrapper


TASKLIST = [
    "tomato salad", "lettuce salad", "onion salad",
    "lettuce-tomato salad", "onion-tomato salad",
    "lettuce-onion salad", "lettuce-onion-tomato salad",
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed(42)

    # Create env
    env_params = {
        'grid_dim': [7, 7], 'map_type': 'A', 'n_agent': 3,
        'task': TASKLIST[6],
        'rewardList': {"subtask finished": 10, "correct delivery": 200,
                       "wrong delivery": -5, "step penalty": -0.1},
        'debug': False,
    }
    env = OvercookedMacEnvWrapper(Overcooked_MA_V1(**env_params))
    print(f"Env: n_agent={env.n_agent}, obs={env.obs_size}, act={env.n_action}")

    config = {
        "n_agent": 3, "seed": 42, "device": "cpu",
        "total_epi": 200, "gamma": 0.99,
        "a_lr": 5e-4, "c_lr": 5e-4, "c_train_iteration": 1,
        "eps_start": 0.5, "eps_end": 0.01, "eps_stable_at": 100,
        "c_hys_start": 1.0, "c_hys_end": 1.0,
        "adv_hys_start": 1.0, "adv_hys_end": 1.0,
        "hys_stable_at": 1, "critic_hys": False, "adv_hys": False,
        "etrpy_w_start": 0.01, "etrpy_w_end": 0.001, "etrpy_w_stable_at": 100,
        "train_freq": 8, "c_target_update_freq": 50, "c_target_soft_update": True,
        "n_train_repeat": 4, "n_minibatch": 4, "tau": 0.01,
        "n_step_TD": 0, "TD_lambda": 0.0, "GAE_lambda": 0.95,
        "a_mlp_layer_size": [64, 64], "a_rnn_layer_size": 64,
        "c_mlp_layer_size": [64, 64], "c_rnn_layer_size": 64,
        "grad_clip_value": None, "grad_clip_norm": 10.0,
        "obs_last_action": False, "eval_policy": True,
        "eval_freq": 40, "eval_num_epi": 8,
        "sample_epi": False, "trace_len": 200,
        "time_emb": True, "time_emb_actor": True,
        "clip_ratio": 0.1, "parallel": True, "n_env": 2,
        "env_terminate_step": 200,
        "share_encoder": True, "use_attention": True,
        "cc_n_head": 2, "enc_n_head": 4, "n_layer": 1,
        "value_head": "concat", "time_emb_alg": "sinu", "time_emb_dim": 4,
        "state": None, "use_actor_ln": False, "duplicate": False,
        "max_checkpoint": 2, "vf_coef": 0.5, "use_popart": False,
        "wandb": False, "save_dir": "smoke_test_extended", "resume": False,
        # PASS
        "smc_enabled": True, "n_goal_types": 10, "goal_config": None,
        "goal_source": "smc", "smc_strategy": "rule_based",
        "smc_max_iterations": 3, "smc_v_threshold": 0.0,
        "smc_warmup_episodes": 20,
        "smc_warmup_critic_loss_threshold": None,
        "smc_trigger_mode": "episode_start+periodic",
        "smc_periodic_steps": 30,
        "lambda_llm_init": 0.1, "lambda_llm_decay_steps": 10000,
        "vs_replan_threshold": 3,
    }

    print(f"Training 200 episodes on CPU...")
    t0 = time.time()
    algo = PASS_ACAC(env, **config)
    algo.learn()
    total = time.time() - t0

    print(f"\n{'='*60}")
    print(f"EXTENDED SMOKE TEST RESULTS ({total:.0f}s)")
    print(f"{'='*60}")
    print(f"Eval returns ({len(algo.eval_returns)} evals):")
    for i, r in enumerate(algo.eval_returns):
        print(f"  Eval {i+1}: {r:.2f}")

    train_r = algo.envs_runner.train_returns
    # Show train return trend in chunks of 40
    for start in range(0, len(train_r), 40):
        chunk = train_r[start:start+40]
        print(f"  Train epi {start}-{start+len(chunk)-1}: mean={np.mean(chunk):.2f}, "
              f"min={np.min(chunk):.2f}, max={np.max(chunk):.2f}")

    # Check convergence: is last eval better than first?
    if len(algo.eval_returns) >= 2:
        improvement = algo.eval_returns[-1] - algo.eval_returns[0]
        print(f"\nEval improvement: {improvement:+.2f} "
              f"({algo.eval_returns[0]:.2f} → {algo.eval_returns[-1]:.2f})")
        if improvement > 0:
            print("✓ Positive learning signal detected")
        else:
            print("⚠ No clear improvement (expected for 200 episodes)")

    print(f"\nTotal time: {total:.0f}s")


if __name__ == '__main__':
    main()
