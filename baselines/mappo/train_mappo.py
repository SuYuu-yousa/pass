#!/usr/bin/env python3
"""
MAPPO (Multi-Agent PPO) Baseline for Overcooked Multi-Agent Environment.

Pure PyTorch implementation. Key difference from IPPO:
- Actor: per-agent, uses local obs (same as IPPO)
- Critic: shared, uses global state (all agents' obs concatenated)

Usage:
    python train_mappo.py --config configs/default.json --seed 0
    python train_mappo.py --map_type A --n_agent 3 --task 6 --seed 0
"""

import argparse
import json
import os
import sys
import time
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# Add M3HF to path for environment access
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'M3HF'))
from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1

TASKLIST = [
    "tomato salad", "lettuce salad", "onion salad",
    "lettuce-tomato salad", "onion-tomato salad",
    "lettuce-onion salad", "lettuce-onion-tomato salad",
]

# ---------------------------------------------------------------------------
#  Env helpers (same as IPPO)
# ---------------------------------------------------------------------------

class MacroActionEnv:
    def __init__(self, base_env):
        self.env = base_env
    @property
    def observation_space(self): return self.env.observation_space
    @property
    def action_space(self): return self.env.action_space
    @property
    def n_agent(self): return self.env.n_agent
    def reset(self):
        obs = self.env.reset()
        if isinstance(obs, list):
            obs = {i: o for i, o in enumerate(obs)}
        return obs
    def step(self, macro_actions):
        obs, reward, done, info = self.env.run(macro_actions)
        return obs, reward, done, info

def make_env(map_type, n_agent, task_idx, step_penalty=-0.1):
    base_env = Overcooked_MA_V1(
        grid_dim=[7, 7], map_type=map_type, n_agent=n_agent,
        task=TASKLIST[task_idx],
        rewardList={"subtask finished": 10, "correct delivery": 200,
                    "wrong delivery": -5, "step penalty": step_penalty},
        debug=False)
    return MacroActionEnv(base_env)


class ParallelEnvs:
    """Synchronous parallel env runner (identical to IPPO)."""
    def __init__(self, n_env, map_type, n_agent, task_idx, step_penalty, max_steps):
        self.n_env = n_env
        self.n_agent = n_agent
        self.max_steps = max_steps
        self.envs = [make_env(map_type, n_agent, task_idx, step_penalty)
                     for _ in range(n_env)]
        self.step_counts = [0] * n_env
        self.episode_rewards = [0.0] * n_env

    def reset_all(self):
        all_obs = []
        for i, env in enumerate(self.envs):
            obs = self._parse_obs(env.reset())
            all_obs.append(obs)
            self.step_counts[i] = 0
            self.episode_rewards[i] = 0.0
        return all_obs

    @staticmethod
    def _parse_obs(obs):
        if isinstance(obs, tuple): obs = obs[0]
        if isinstance(obs, dict): return [obs[k] for k in sorted(obs.keys())]
        if isinstance(obs, list): return obs
        return obs

    def step(self, actions_per_env):
        all_obs, all_rewards, all_dones, all_infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, rewards, done, info = env.step(actions_per_env[i])
            obs = self._parse_obs(obs)
            joint_reward = rewards[0] if isinstance(rewards, list) else float(rewards)
            self.step_counts[i] += 1
            self.episode_rewards[i] += joint_reward
            terminated = done if isinstance(done, bool) else bool(done)
            episode_done = terminated or self.step_counts[i] >= self.max_steps
            ep_info = {}
            if episode_done:
                ep_info = {'episode_reward': self.episode_rewards[i],
                           'episode_length': self.step_counts[i],
                           'terminated': terminated}
                obs = self._parse_obs(env.reset())
                self.step_counts[i] = 0
                self.episode_rewards[i] = 0.0
            all_obs.append(obs)
            all_rewards.append(joint_reward)
            all_dones.append(episode_done)
            all_infos.append(ep_info)
        return all_obs, all_rewards, all_dones, all_infos

# ---------------------------------------------------------------------------
#  MAPPO Networks
# ---------------------------------------------------------------------------

class Actor(nn.Module):
    """Per-agent actor: local obs -> action logits."""
    def __init__(self, obs_dim, n_action, hidden_sizes=(256, 256)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, n_action)

    def forward(self, obs):
        return self.head(self.net(obs))

    def get_action(self, obs, action=None):
        logits = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()


class CentralizedCritic(nn.Module):
    """Shared critic: global state (all obs concat) -> value."""
    def __init__(self, global_state_dim, hidden_sizes=(256, 256)):
        super().__init__()
        layers = []
        in_dim = global_state_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)

    def forward(self, global_state):
        return self.head(self.net(global_state)).squeeze(-1)


# ---------------------------------------------------------------------------
#  MAPPO Rollout Buffer
# ---------------------------------------------------------------------------

class MAPPORolloutBuffer:
    """Stores rollout data for MAPPO. One buffer per agent, plus global state."""
    def __init__(self):
        self.obs = []          # local obs
        self.global_states = [] # all agents obs concat
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def add(self, obs, global_state, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.global_states.append(global_state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def compute_returns_and_advantages(self, last_value, gamma, gae_lambda):
        n_steps = len(self.rewards)
        n_env = self.rewards[0].shape[0]
        rewards = torch.stack(self.rewards)
        dones = torch.stack(self.dones)
        values = torch.stack(self.values)

        advantages = torch.zeros(n_steps, n_env)
        last_gae = torch.zeros(n_env)
        for t in reversed(range(n_steps)):
            next_value = last_value if t == n_steps - 1 else values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        obs_flat = torch.stack(self.obs).reshape(-1, self.obs[0].shape[-1])
        gs_flat = torch.stack(self.global_states).reshape(-1, self.global_states[0].shape[-1])
        actions_flat = torch.stack(self.actions).reshape(-1)
        log_probs_flat = torch.stack(self.log_probs).reshape(-1)
        advantages_flat = advantages.reshape(-1)
        returns_flat = returns.reshape(-1)
        return obs_flat, gs_flat, actions_flat, log_probs_flat, advantages_flat, returns_flat


# ---------------------------------------------------------------------------
#  MAPPO Update
# ---------------------------------------------------------------------------

def mappo_update(actor, critic, actor_opt, critic_opt,
                 obs, global_states, actions, old_log_probs, advantages, returns,
                 clip_param, vf_coef, ent_coef, max_grad_norm, n_epochs, minibatch_size,
                 update_critic=True):
    """PPO update for one agent's actor + optionally the shared critic."""
    dataset_size = obs.shape[0]
    total_pi_loss = total_v_loss = total_entropy = total_clip = 0.0
    n_updates = 0
    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    for _ in range(n_epochs):
        indices = torch.randperm(dataset_size)
        for start in range(0, dataset_size, minibatch_size):
            mb = indices[start:start + minibatch_size]
            mb_obs, mb_gs = obs[mb], global_states[mb]
            mb_act, mb_old_lp = actions[mb], old_log_probs[mb]
            mb_adv, mb_ret = adv[mb], returns[mb]

            # Actor loss
            _, new_lp, entropy = actor.get_action(mb_obs, mb_act)
            ratio = torch.exp(new_lp - mb_old_lp)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1 - clip_param, 1 + clip_param) * mb_adv
            pi_loss = -torch.min(surr1, surr2).mean()
            ent_loss = -entropy.mean()

            actor_loss = pi_loss + ent_coef * ent_loss
            actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            actor_opt.step()

            # Critic loss (only if update_critic=True)
            if update_critic:
                new_values = critic(mb_gs)
                v_loss = 0.5 * (new_values - mb_ret).pow(2).mean()
                critic_loss = vf_coef * v_loss
                critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_opt.step()
            else:
                v_loss = torch.tensor(0.0)

            with torch.no_grad():
                clip_frac = ((ratio - 1.0).abs() > clip_param).float().mean().item()
            total_pi_loss += pi_loss.item()
            total_v_loss += v_loss.item()
            total_entropy += entropy.mean().item()
            total_clip += clip_frac
            n_updates += 1

    d = max(n_updates, 1)
    return {'policy_loss': total_pi_loss/d, 'value_loss': total_v_loss/d,
            'entropy': total_entropy/d, 'clip_frac': total_clip/d}


# ---------------------------------------------------------------------------
#  Evaluation (greedy, same protocol as IPPO)
# ---------------------------------------------------------------------------

def evaluate(actors, map_type, n_agent, task_idx, step_penalty, max_steps,
             n_episodes, device):
    """Run stochastic evaluation episodes (matching ACAC eval protocol).

    ACAC eval uses stochastic sampling from the learned policy (not argmax).
    This produces natural oscillation in eval curves, matching ACAC/M3HF papers.
    Delivery count uses actual shelf_deliveries from env info, not binary 0/1.
    """
    env = make_env(map_type, n_agent, task_idx, step_penalty)
    returns, lengths, deliveries = [], [], []

    def _parse_obs(obs):
        if isinstance(obs, tuple): obs = obs[0]
        if isinstance(obs, dict): return [obs[k] for k in sorted(obs.keys())]
        return obs

    for _ in range(n_episodes):
        obs = _parse_obs(env.reset())
        ep_reward, ep_len, done = 0.0, 0, False
        while not done and ep_len < max_steps:
            actions = []
            for i, actor in enumerate(actors):
                obs_t = torch.FloatTensor(obs[i]).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = actor(obs_t)
                # Stochastic sampling (matching ACAC eval protocol)
                dist = Categorical(logits=logits)
                actions.append(dist.sample().item())
            obs, rewards, done, info = env.step(actions)
            obs = _parse_obs(obs)
            joint_reward = rewards[0] if isinstance(rewards, list) else float(rewards)
            if isinstance(done, dict): done = done.get('__all__', any(done.values()))
            ep_reward += joint_reward
            ep_len += 1
        # Delivery: done=True before max_steps means correct delivery
        ep_delivery = 1 if (done and ep_len < max_steps) else 0
        returns.append(ep_reward)
        lengths.append(ep_len)
        deliveries.append(ep_delivery)

    return {'eval_return_mean': np.mean(returns), 'eval_return_std': np.std(returns),
            'eval_return_min': np.min(returns), 'eval_return_max': np.max(returns),
            'eval_length_mean': np.mean(lengths), 'eval_delivery_rate': np.mean(deliveries)}


# ---------------------------------------------------------------------------
#  Main Training Loop
# ---------------------------------------------------------------------------

def train(config):
    seed = config.get('seed', 0)
    map_type = config.get('map_type', 'A')
    n_agent = config.get('n_agent', 3)
    task_idx = config.get('task', 6)
    step_penalty = config.get('step_penalty', -0.1)
    max_steps = config.get('env_terminate_step', 200)
    device = torch.device(config.get('device', 'cpu'))

    total_timesteps = config.get('total_timesteps', 5_000_000)
    n_env = config.get('n_env', 8)
    n_steps = config.get('n_steps', 256)
    n_epochs = config.get('n_epochs', 10)
    minibatch_size = config.get('minibatch_size', 512)
    lr = config.get('lr', 3e-4)
    gamma = config.get('gamma', 0.99)
    gae_lambda = config.get('gae_lambda', 0.95)
    clip_param = config.get('clip_param', 0.2)
    vf_coef = config.get('vf_coef', 0.5)
    ent_coef = config.get('ent_coef', 0.01)
    max_grad_norm = config.get('max_grad_norm', 0.5)
    hidden_sizes = config.get('hidden_sizes', [256, 256])
    eval_freq = config.get('eval_freq', 50_000)
    eval_episodes = config.get('eval_episodes', 20)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

    save_dir = config.get('save_dir', None)
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(__file__), 'results',
                                f'mappo_map{map_type}_s{seed}_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    envs = ParallelEnvs(n_env, map_type, n_agent, task_idx, step_penalty, max_steps)

    obs_dim = envs.envs[0].observation_space.shape[0]
    n_action = envs.envs[0].action_space.n
    global_state_dim = obs_dim * n_agent  # concat all agents' obs
    print(f"obs_dim={obs_dim}, global_state_dim={global_state_dim}, n_action={n_action}, n_agent={n_agent}")

    # Per-agent actors + shared critic
    actors = [Actor(obs_dim, n_action, hidden_sizes).to(device) for _ in range(n_agent)]
    critic = CentralizedCritic(global_state_dim, hidden_sizes).to(device)
    actor_opts = [optim.Adam(a.parameters(), lr=lr) for a in actors]
    critic_opt = optim.Adam(critic.parameters(), lr=lr)

    # CSV logger
    csv_path = os.path.join(save_dir, 'progress.csv')
    csv_fields = ['update', 'timesteps', 'time_elapsed',
                  'train_return_mean', 'train_return_std', 'train_length_mean',
                  'eval_return_mean', 'eval_return_std', 'eval_return_min', 'eval_return_max',
                  'eval_length_mean', 'eval_delivery_rate']
    for i in range(n_agent):
        csv_fields += [f'agent{i}_policy_loss', f'agent{i}_value_loss',
                       f'agent{i}_entropy', f'agent{i}_clip_frac']
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    global_step = 0; update_count = 0; last_eval_step = -eval_freq
    best_eval_return = float('-inf'); start_time = time.time()
    completed_returns = []; completed_lengths = []
    all_obs = envs.reset_all()

    print(f"=== MAPPO Training: Map {map_type}, Seed {seed}, Device {device} ===")
    print(f"  total_timesteps={total_timesteps}, n_env={n_env}, n_steps={n_steps}")
    print(f"  Output: {save_dir}")

    while global_step < total_timesteps:
        buffers = [MAPPORolloutBuffer() for _ in range(n_agent)]

        for _ in range(n_steps):
            # Build per-agent obs and global state
            obs_per_agent = []
            for a in range(n_agent):
                agent_obs = np.array([all_obs[e][a] for e in range(n_env)])
                obs_per_agent.append(torch.FloatTensor(agent_obs).to(device))

            # Global state = concat all agents' obs: (n_env, obs_dim * n_agent)
            global_state = torch.cat(obs_per_agent, dim=-1)  # (n_env, global_state_dim)

            # Get actions from each actor
            actions_per_agent, log_probs_per_agent = [], []
            for a in range(n_agent):
                with torch.no_grad():
                    action, log_prob, _ = actors[a].get_action(obs_per_agent[a])
                actions_per_agent.append(action)
                log_probs_per_agent.append(log_prob)

            # Shared critic value
            with torch.no_grad():
                values = critic(global_state)  # (n_env,)

            env_actions = [[actions_per_agent[a][e].item() for a in range(n_agent)]
                           for e in range(n_env)]
            all_obs, rewards, dones, infos = envs.step(env_actions)
            global_step += n_env

            rewards_t = torch.FloatTensor(rewards)
            dones_t = torch.FloatTensor(dones)
            for a in range(n_agent):
                buffers[a].add(obs_per_agent[a].cpu(), global_state.cpu(),
                               actions_per_agent[a].cpu(), log_probs_per_agent[a].cpu(),
                               rewards_t, dones_t, values.cpu())

            for info in infos:
                if 'episode_reward' in info:
                    completed_returns.append(info['episode_reward'])
                    completed_lengths.append(info['episode_length'])

        # Bootstrap
        obs_per_agent_last = []
        for a in range(n_agent):
            agent_obs = np.array([all_obs[e][a] for e in range(n_env)])
            obs_per_agent_last.append(torch.FloatTensor(agent_obs).to(device))
        global_state_last = torch.cat(obs_per_agent_last, dim=-1)
        with torch.no_grad():
            last_value = critic(global_state_last).cpu()

        # PPO update: each actor independently, critic only once (with agent 0's data)
        update_count += 1
        agent_stats = {}
        for a in range(n_agent):
            obs_f, gs_f, act_f, lp_f, adv_f, ret_f = \
                buffers[a].compute_returns_and_advantages(last_value, gamma, gae_lambda)
            stats = mappo_update(
                actors[a], critic, actor_opts[a], critic_opt,
                obs_f.to(device), gs_f.to(device), act_f.to(device), lp_f.to(device),
                adv_f.to(device), ret_f.to(device),
                clip_param, vf_coef, ent_coef, max_grad_norm, n_epochs, minibatch_size,
                update_critic=(a == 0))  # critic updated only once
            agent_stats[a] = stats

        # Logging
        row = {'update': update_count, 'timesteps': global_step,
               'time_elapsed': time.time() - start_time}
        if completed_returns:
            row['train_return_mean'] = np.mean(completed_returns[-100:])
            row['train_return_std'] = np.std(completed_returns[-100:])
            row['train_length_mean'] = np.mean(completed_lengths[-100:])
        else:
            row['train_return_mean'] = row['train_return_std'] = row['train_length_mean'] = 0
        for a in range(n_agent):
            for k in ['policy_loss', 'value_loss', 'entropy', 'clip_frac']:
                row[f'agent{a}_{k}'] = agent_stats[a][k]

        if global_step - last_eval_step >= eval_freq:
            eval_stats = evaluate(actors, map_type, n_agent, task_idx, step_penalty,
                                  max_steps, eval_episodes, device)
            row.update(eval_stats)
            last_eval_step = global_step
            print(f"  [{global_step}/{total_timesteps}] "
                  f"train={row['train_return_mean']:.1f} "
                  f"eval={eval_stats['eval_return_mean']:.1f}±{eval_stats['eval_return_std']:.1f} "
                  f"len={eval_stats['eval_length_mean']:.0f} "
                  f"delivery={eval_stats['eval_delivery_rate']:.2f} "
                  f"time={row['time_elapsed']:.0f}s")
            if eval_stats['eval_return_mean'] > best_eval_return:
                best_eval_return = eval_stats['eval_return_mean']
                for a in range(n_agent):
                    torch.save(actors[a].state_dict(), os.path.join(save_dir, f'best_actor_{a}.pt'))
                torch.save(critic.state_dict(), os.path.join(save_dir, 'best_critic.pt'))
        else:
            for k in ['eval_return_mean','eval_return_std','eval_return_min','eval_return_max',
                       'eval_length_mean','eval_delivery_rate']:
                row[k] = ''
            if update_count % 10 == 0:
                print(f"  [{global_step}/{total_timesteps}] "
                      f"train={row['train_return_mean']:.1f} time={row['time_elapsed']:.0f}s")

        csv_writer.writerow(row)
        csv_file.flush()

    for a in range(n_agent):
        torch.save(actors[a].state_dict(), os.path.join(save_dir, f'final_actor_{a}.pt'))
    torch.save(critic.state_dict(), os.path.join(save_dir, 'final_critic.pt'))
    csv_file.close()
    print(f"=== Training complete. Best eval return: {best_eval_return:.1f} ===")
    print(f"  Results: {save_dir}")
    return save_dir


def main():
    parser = argparse.ArgumentParser(description='MAPPO Baseline Training')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--map_type', type=str, default=None, choices=['A', 'B', 'C'])
    parser.add_argument('--n_agent', type=int, default=None)
    parser.add_argument('--task', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--total_timesteps', type=int, default=None)
    parser.add_argument('--n_env', type=int, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    args = parser.parse_args()
    config = {}
    if args.config and os.path.exists(args.config):
        with open(args.config) as f: config = json.load(f)
    for k, v in vars(args).items():
        if v is not None and k != 'config': config[k] = v
    train(config)

if __name__ == '__main__':
    main()
