#!/usr/bin/env python3
"""Run original ACAC source code on easy 2a (task3) with ACAC original hyperparams."""

import sys
import os
import random
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'acac'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'M3HF'))

from acac.acac_marl.algs.acac import AgentCentricActorCritic
from acac.acac_marl.cores.acac.utils import Linear_Decay, save_train_data, save_test_data, save_policies
from acac.acac_marl.misc.logging_utils import setup_logger
from acac.acac_marl import PROJECT_DIR
from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1

TASKLIST = [
    "tomato salad", "lettuce salad", "onion salad",
    "lettuce-tomato salad", "onion-tomato salad",
    "lettuce-onion salad", "lettuce-onion-tomato salad",
]


class OvercookedMacEnvWrapper:
    def __init__(self, env):
        self.env = env
    @property
    def n_agent(self): return self.env.n_agent
    @property
    def obs_size(self): return self.env.obs_size
    @property
    def n_action(self): return self.env.n_action
    @property
    def action_spaces(self): return self.env.action_spaces
    @property
    def observation_space(self): return self.env.observation_space
    @property
    def action_space(self): return self.env.action_space
    @property
    def macroAgent(self): return self.env.macroAgent
    def reset(self): return self.env.reset()
    def step(self, macro_actions):
        return self.env.run(macro_actions)
    def get_avail_actions(self): return self.env.get_avail_actions()


def main():
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_env = Overcooked_MA_V1(
        grid_dim=[7, 7], map_type="A", n_agent=2,
        task=TASKLIST[3],
        rewardList={"subtask finished": 10, "correct delivery": 200,
                    "wrong delivery": -5, "step penalty": -0.1},
        debug=False,
    )
    env = OvercookedMacEnvWrapper(base_env)

    save_dir = "original_acac_easy_2a"
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'performance', save_dir, 'ckpt'), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_DIR, 'data', 'policy_nns', save_dir), exist_ok=True)

    setup_logger(
        exp_prefix=save_dir, variant={}, snapshot_mode='gap_and_last',
        snapshot_gap=100, env_name="ovcA7_2a", seed=seed,
    )

    # Exact ACAC original hyperparams from acac.json + ovcA7.json
    config = {
        "env_terminate_step": 200,
        "n_env": 8,
        "n_agent": 2,
        "seed": seed,
        "device": "cuda",
        "total_epi": 100000,
        "gamma": 0.99,
        "a_lr": 3e-4,
        "c_lr": 3e-4,
        "c_train_iteration": 1,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_stable_at": 20000,
        "c_hys_start": 1.0,
        "c_hys_end": 1.0,
        "adv_hys_start": 1.0,
        "adv_hys_end": 1.0,
        "hys_stable_at": 4000,
        "critic_hys": False,
        "adv_hys": False,
        "etrpy_w_start": 0.0,
        "etrpy_w_end": 0.0,
        "etrpy_w_stable_at": 4000,
        "train_freq": 8,
        "c_target_update_freq": 32,
        "c_target_soft_update": False,
        "n_train_repeat": 5,
        "n_minibatch": 8,
        "tau": 0.01,
        "n_step_TD": 5,
        "TD_lambda": 0.0,
        "GAE_lambda": 0.95,
        "a_mlp_layer_size": [128, 64],
        "a_rnn_layer_size": 64,
        "c_mlp_layer_size": [128, 64],
        "c_rnn_layer_size": 64,
        "grad_clip_value": None,
        "grad_clip_norm": 0,
        "obs_last_action": False,
        "eval_policy": True,
        "eval_freq": 200,
        "eval_num_epi": 20,
        "sample_epi": True,
        "trace_len": 20,
        "time_emb": True,
        "time_emb_actor": True,
        "clip_ratio": 0.01,
        "parallel": True,
        "share_encoder": False,
        "use_attention": True,
        "cc_n_head": 2,
        "enc_n_head": 4,
        "n_layer": 1,
        "value_head": "mean_linear",
        "time_emb_alg": "sinu",
        "time_emb_dim": 2,
        "state": None,
        "use_actor_ln": True,
        "duplicate": False,
        "max_checkpoint": 10,
        "vf_coef": 1.0,
        "use_popart": True,
        "wandb": False,
        "save_dir": save_dir,
        "resume": False,
    }

    print("Running ORIGINAL ACAC (AgentCentricActorCritic) on easy 2a")
    print(f"obs_size={env.obs_size}, n_action={env.n_action}")
    algo = AgentCentricActorCritic(env, **config)
    algo.learn()


if __name__ == '__main__':
    main()
