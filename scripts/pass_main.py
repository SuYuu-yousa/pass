#!/usr/bin/env python3
"""
PASS Framework entry script.

Usage:
    python pass_main.py --config params/default.json
    python pass_main.py --config params/default.json --seed 42 --smc_strategy llm
    python pass_main.py --config ../configs/ablation_no_smc.json --seed 1
"""

import argparse
import json
import os
import sys
import random
import numpy as np
import torch

# Ensure pass_marl and env are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'M3HF'))

from pass_marl.algs.pass_acac import PASS_ACAC
from pass_marl.misc.logging_utils import setup_logger

# Use ACAC's env version (supports rand_start), fall back to M3HF's
try:
    from acac.env.overcooked_env.overcooked_MA_V1 import Overcooked_MA_V1
except ImportError:
    from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1


TASKLIST = [
    "tomato salad", "lettuce salad", "onion salad",
    "lettuce-tomato salad", "onion-tomato salad",
    "lettuce-onion salad", "lettuce-onion-tomato salad",
]


class OvercookedMacEnvWrapper:
    """Lightweight macro-action wrapper. Bypasses gym/gymnasium registration.

    Matches ACAC's MacEnvWrapper interface:
    - reset() returns List[array] (not tuple)
    - step() calls env.run() for macro-actions
    """

    def __init__(self, env):
        self.env = env

    @property
    def n_agent(self):
        return self.env.n_agent

    @property
    def obs_size(self):
        return self.env.obs_size

    @property
    def n_action(self):
        return self.env.n_action

    @property
    def action_spaces(self):
        return self.env.action_spaces

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def macroAgent(self):
        return self.env.macroAgent

    def reset(self):
        return self.env.reset()  # returns List[array]

    def step(self, macro_actions):
        obs, reward, done, info = self.env.run(macro_actions)
        return obs, reward, done, info

    def action_space_sample(self):
        return self.env.macro_action_sample()

    def get_avail_actions(self):
        return self.env.get_avail_actions()


def make_env(config):
    """Create Overcooked environment from config dict."""
    task_idx = config.pop('task', 6)
    rewardList = {
        "subtask finished": 10,
        "correct delivery": 200,
        "wrong delivery": -5,
        "step penalty": config.pop('step_penalty', -0.1),
    }
    env_params = {
        'grid_dim': config.pop('grid_dim', [7, 7]),
        'map_type': config.pop('map_type', 'A'),
        'n_agent': config.get('n_agent', 3),
        'task': TASKLIST[task_idx],
        'rewardList': rewardList,
        'debug': False,
        'rand_start': config.pop('rand_start', False),
    }
    base_env = Overcooked_MA_V1(**env_params)
    env = OvercookedMacEnvWrapper(base_env)
    return env, env_params


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='PASS Framework Training')
    parser.add_argument('--config', type=str, default='params/default.json',
                        help='Path to JSON config file')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--env_name', type=str, default=None)
    parser.add_argument('--map_type', type=str, default=None, choices=['A', 'B', 'C'])
    parser.add_argument('--n_agent', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--total_epi', type=int, default=None)
    parser.add_argument('--smc_enabled', type=str, default=None, help='true/false')
    parser.add_argument('--smc_strategy', type=str, default=None,
                        choices=['llm', 'mock_llm', 'rule_based', 'none'])
    parser.add_argument('--goal_source', type=str, default=None,
                        choices=['smc', 'random', 'none'])
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default='pass_marl')

    args = parser.parse_args()

    # Load config
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), config_path)
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Override with CLI args
    cli_overrides = {k: v for k, v in vars(args).items()
                     if v is not None and k != 'config'}
    if 'smc_enabled' in cli_overrides:
        cli_overrides['smc_enabled'] = cli_overrides['smc_enabled'].lower() == 'true'
    config.update(cli_overrides)

    # Extract env_name for save_dir (before popping env params)
    env_name = config.get('env_name', 'ovcA7')
    n_agent = config.get('n_agent', 3)

    # Set seed
    seed = config.get('seed', 0)
    set_seed(seed)

    # Set save_dir
    if 'save_dir' not in config or config['save_dir'] is None:
        strategy = config.get('smc_strategy', 'v3')
        config['save_dir'] = f'pass_{env_name}_s{seed}'

    if 'resume' not in config:
        config['resume'] = False

    # Enforce share_encoder constraints (mirrors ACAC main logic)
    if config.get('share_encoder', False):
        a_mlp = config.get('a_mlp_layer_size', [64, 64])
        c_mlp = config.get('c_mlp_layer_size', [128, 64])
        if a_mlp[0] != c_mlp[0]:
            a_mlp[0] = c_mlp[0]
            config['a_mlp_layer_size'] = a_mlp
        if config.get('a_rnn_layer_size', 64) != config.get('c_rnn_layer_size', 64):
            config['a_rnn_layer_size'] = config.get('c_rnn_layer_size', 64)
        if config.get('time_emb', False) and not config.get('time_emb_actor', False):
            config['time_emb_actor'] = True
    if config.get('time_emb_actor', False):
        config['time_emb'] = True

    # Pop env_name (not a PASS_ACAC param)
    config.pop('env_name', None)

    # Create env (pops env-specific keys from config)
    env, env_params = make_env(config)
    # Pass task name to PASS_ACAC for SubtaskPlanner
    config['task_name'] = env_params['task']
    print(f'Environment: {env_name}, n_agent={n_agent}')
    print(f'obs_size={env.obs_size}, n_action={env.n_action}')
    print(f'env_params: {env_params}')

    # Create output directories (mirrors ACAC's acac_main.py)
    from acac.acac_marl import PROJECT_DIR
    save_dir = config.get('save_dir', 'pass_default')
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'performance', save_dir, 'ckpt'), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'policy_nns', save_dir), exist_ok=True)

    # Print config
    print("=== PASS Config ===")
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")
    print("===================")

    # Setup logger (saves progress.csv + debug.log)
    setup_logger(
        exp_prefix=save_dir,
        variant=config,
        snapshot_mode='gap_and_last',
        snapshot_gap=100,
        env_name=env_name,
        seed=seed,
    )

    # Create and run PASS_ACAC
    algo = PASS_ACAC(env, **config)
    algo.learn()


if __name__ == '__main__':
    main()
