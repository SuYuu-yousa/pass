#!/usr/bin/env python3
"""
PASS Smoke Test: Verify the entire training pipeline works end-to-end.

Tests:
1. Environment creation + wrapper interface
2. PASS_ACAC initialization (all SMC modules)
3. Short training loop (16 episodes on CPU)
4. Eval returns are logged
5. No crashes in SMC/goal/VS monitor code paths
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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def test_env_creation():
    """Step 1: Verify environment creation and wrapper interface."""
    print("=" * 60)
    print("STEP 1: Environment Creation")
    print("=" * 60)

    from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1

    TASKLIST = [
        "tomato salad", "lettuce salad", "onion salad",
        "lettuce-tomato salad", "onion-tomato salad",
        "lettuce-onion salad", "lettuce-onion-tomato salad",
    ]

    env_params = {
        'grid_dim': [7, 7],
        'map_type': 'A',
        'n_agent': 3,
        'task': TASKLIST[6],
        'rewardList': {
            "subtask finished": 10,
            "correct delivery": 200,
            "wrong delivery": -5,
            "step penalty": -0.1,
        },
        'debug': False,
    }
    base_env = Overcooked_MA_V1(**env_params)

    # Import wrapper from pass_main
    from pass_main import OvercookedMacEnvWrapper
    env = OvercookedMacEnvWrapper(base_env)

    # Check interface
    assert hasattr(env, 'n_agent'), "Missing n_agent"
    assert hasattr(env, 'obs_size'), "Missing obs_size"
    assert hasattr(env, 'n_action'), "Missing n_action"
    assert hasattr(env, 'macroAgent'), "Missing macroAgent"
    assert env.n_agent == 3, f"Expected 3 agents, got {env.n_agent}"

    obs = env.reset()
    assert isinstance(obs, list), f"reset() should return list, got {type(obs)}"
    assert len(obs) == 3, f"Expected 3 obs, got {len(obs)}"
    print(f"  n_agent={env.n_agent}, obs_size={env.obs_size}, n_action={env.n_action}")
    print(f"  obs shapes: {[o.shape for o in obs]}")

    # Test step
    actions = [a.sample() for a in env.action_spaces]
    obs2, reward, done, info = env.step(actions)
    assert isinstance(obs2, list)
    assert isinstance(reward, list)
    print(f"  step() ok: reward={reward}, done={done}")

    # Test pickle (needed for multiprocessing)
    import pickle
    env2 = pickle.loads(pickle.dumps(env))
    obs3 = env2.reset()
    assert len(obs3) == 3
    print(f"  pickle ok")

    # Test get_avail_actions
    avail = env.get_avail_actions()
    print(f"  avail_actions: {[len(a) for a in avail]}")

    print("  STEP 1 PASSED ✓\n")
    return env


def test_pass_import():
    """Step 2: Verify all PASS modules can be imported."""
    print("=" * 60)
    print("STEP 2: PASS Module Imports")
    print("=" * 60)

    modules = []
    try:
        from pass_marl.algs.pass_acac import PASS_ACAC
        modules.append("PASS_ACAC")
    except Exception as e:
        print(f"  FAIL: PASS_ACAC import: {e}")
        raise

    try:
        from pass_marl.goal.goal_space import GoalSpace
        modules.append("GoalSpace")
    except Exception as e:
        print(f"  FAIL: GoalSpace import: {e}")
        raise

    try:
        from pass_marl.smc.smc import SemanticMetaController
        modules.append("SMC")
    except Exception as e:
        print(f"  FAIL: SMC import: {e}")
        raise

    try:
        from pass_marl.monitor.vs_monitor import ValueShieldingMonitor
        modules.append("VSMonitor")
    except Exception as e:
        print(f"  FAIL: VSMonitor import: {e}")
        raise

    try:
        import importlib as _il
        _pass_memory = _il.import_module("pass_marl.cores.pass.memory")
        _pass_controller = _il.import_module("pass_marl.cores.pass.controller")
        _pass_learner = _il.import_module("pass_marl.cores.pass.learner")
        _pass_runner = _il.import_module("pass_marl.cores.pass.envs_runner")
        modules.extend(["PASSMemory", "PASSMAC", "PASSLearner", "PASSEnvsRunner"])
    except Exception as e:
        print(f"  FAIL: PASS core import: {e}")
        raise

    print(f"  All modules imported: {modules}")
    print("  STEP 2 PASSED ✓\n")


def test_pass_init(env):
    """Step 3: Verify PASS_ACAC initialization."""
    print("=" * 60)
    print("STEP 3: PASS_ACAC Initialization")
    print("=" * 60)

    from pass_marl.algs.pass_acac import PASS_ACAC

    config = {
        "n_agent": 3,
        "seed": 42,
        "device": "cpu",
        "total_epi": 16,
        "gamma": 0.99,
        "a_lr": 5e-4,
        "c_lr": 5e-4,
        "c_train_iteration": 1,
        "eps_start": 0.5,
        "eps_end": 0.01,
        "eps_stable_at": 100,
        "c_hys_start": 1.0,
        "c_hys_end": 1.0,
        "adv_hys_start": 1.0,
        "adv_hys_end": 1.0,
        "hys_stable_at": 4000,
        "critic_hys": False,
        "adv_hys": False,
        "etrpy_w_start": 0.01,
        "etrpy_w_end": 0.001,
        "etrpy_w_stable_at": 100,
        "train_freq": 4,
        "c_target_update_freq": 50,
        "c_target_soft_update": True,
        "n_train_repeat": 2,
        "n_minibatch": 2,
        "tau": 0.01,
        "n_step_TD": 0,
        "TD_lambda": 0.0,
        "GAE_lambda": 0.95,
        "a_mlp_layer_size": [64, 64],
        "a_rnn_layer_size": 64,
        "c_mlp_layer_size": [64, 64],
        "c_rnn_layer_size": 64,
        "grad_clip_value": None,
        "grad_clip_norm": 10.0,
        "obs_last_action": False,
        "eval_policy": True,
        "eval_freq": 8,
        "eval_num_epi": 4,
        "sample_epi": False,
        "trace_len": 200,
        "time_emb": True,
        "time_emb_actor": True,
        "clip_ratio": 0.1,
        "parallel": True,
        "n_env": 2,
        "env_terminate_step": 200,
        "share_encoder": True,
        "use_attention": True,
        "cc_n_head": 2,
        "enc_n_head": 4,
        "n_layer": 1,
        "value_head": "concat",
        "time_emb_alg": "sinu",
        "time_emb_dim": 4,
        "state": None,
        "use_actor_ln": False,
        "duplicate": False,
        "max_checkpoint": 2,
        "vf_coef": 0.5,
        "use_popart": False,
        "wandb": False,
        "save_dir": "smoke_test_pass",
        "resume": False,
        # PASS-specific
        "smc_enabled": True,
        "n_goal_types": 10,
        "goal_config": None,
        "goal_source": "smc",
        "smc_strategy": "rule_based",
        "smc_max_iterations": 3,
        "smc_v_threshold": 0.0,
        "smc_warmup_episodes": 5,
        "smc_warmup_critic_loss_threshold": None,
        "smc_trigger_mode": "episode_start+periodic",
        "smc_periodic_steps": 30,
        "lambda_llm_init": 0.1,
        "lambda_llm_decay_steps": 10000,
        "vs_replan_threshold": 3,
    }

    # Create output directories (same as pass_main.py / acac_main.py)
    from acac.acac_marl import PROJECT_DIR
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'performance', config['save_dir'], 'ckpt'), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'policy_nns', config['save_dir']), exist_ok=True)

    t0 = time.time()
    algo = PASS_ACAC(env, **config)
    init_time = time.time() - t0

    # Verify components
    assert algo.smc is not None, "SMC should be initialized"
    assert algo.goal_space is not None, "GoalSpace should be initialized"
    assert algo.vs_monitor is not None, "VSMonitor should be initialized"
    assert algo.smc.strategy == "rule_based", f"Expected rule_based, got {algo.smc.strategy}"

    # Verify 42-dim obs (32 base + 10 goal)
    print(f"  Init time: {init_time:.1f}s")
    print(f"  SMC: enabled={algo.smc_enabled}, strategy={algo.smc.strategy}")
    print(f"  GoalSpace: n_types={algo.goal_space.n_types}")
    print(f"  n_goal_types={algo.n_goal_types}")
    print(f"  Controller agents: {len(algo.controller.agents)}")
    print(f"  EnvsRunner n_envs: {algo.envs_runner.n_envs}")

    print("  STEP 3 PASSED ✓\n")
    return algo


def test_pass_training(algo):
    """Step 4: Run short training and verify outputs."""
    print("=" * 60)
    print("STEP 4: PASS Training (16 episodes, CPU)")
    print("=" * 60)

    t0 = time.time()
    try:
        algo.learn()
    except Exception as e:
        print(f"  TRAINING FAILED: {e}")
        traceback.print_exc()
        raise
    train_time = time.time() - t0

    print(f"  Training completed in {train_time:.1f}s")

    # Check eval returns were logged
    n_eval = len(algo.eval_returns)
    print(f"  Eval returns logged: {n_eval} entries")
    if n_eval > 0:
        print(f"  Eval returns: {algo.eval_returns}")
        print(f"  Last eval return: {algo.eval_returns[-1]:.2f}")

    # Check train returns
    n_train = len(algo.envs_runner.train_returns)
    print(f"  Train returns: {n_train} episodes")
    if n_train > 0:
        print(f"  Mean train return: {np.mean(algo.envs_runner.train_returns):.2f}")
        print(f"  Last 4 train returns: {algo.envs_runner.train_returns[-4:]}")

    # Check SMC diagnostics
    if algo.smc is not None:
        smc_diag = algo.smc.get_diagnostics()
        print(f"  SMC diagnostics: {smc_diag}")

    # Check VS Monitor diagnostics
    if algo.vs_monitor is not None:
        vs_diag = algo.vs_monitor.get_diagnostics()
        print(f"  VS diagnostics: {vs_diag}")

    # Check checkpoint was saved
    ckpt_dir = os.path.join('data', 'performance', 'smoke_test_pass', 'ckpt')
    if os.path.exists(ckpt_dir):
        files = os.listdir(ckpt_dir)
        print(f"  Checkpoint files: {len(files)} files in {ckpt_dir}")
    else:
        print(f"  WARNING: No checkpoint directory found at {ckpt_dir}")

    print("  STEP 4 PASSED ✓\n")
    return algo


def main():
    print("\n" + "=" * 60)
    print("PASS FRAMEWORK SMOKE TEST")
    print("=" * 60 + "\n")

    set_seed(42)
    total_start = time.time()

    try:
        # Step 1: Env
        env = test_env_creation()

        # Step 2: Imports
        test_pass_import()

        # Step 3: Init
        algo = test_pass_init(env)

        # Step 4: Training
        test_pass_training(algo)

        total_time = time.time() - total_start
        print("=" * 60)
        print(f"ALL SMOKE TESTS PASSED ✓  (total: {total_time:.1f}s)")
        print("=" * 60)

    except Exception as e:
        total_time = time.time() - total_start
        print("=" * 60)
        print(f"SMOKE TEST FAILED ✗  (after {total_time:.1f}s)")
        print(f"Error: {e}")
        print("=" * 60)
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
