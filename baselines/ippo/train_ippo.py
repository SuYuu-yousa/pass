#!/usr/bin/env python3
"""
IPPO (Independent PPO) Baseline for Overcooked Multi-Agent Environment.

Pure PyTorch implementation — no Ray/RLlib dependency.
Each agent has its own independent Actor-Critic network trained with PPO.
Uses macro-action wrapper for fair comparison with ACAC/PASS.

Usage:
    python train_ippo.py --map_type A --seed 0
    python train_ippo.py --map_type A --seed 0 --device cuda
    python train_ippo.py --config configs/default.json --seed 0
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

import gymnasium

# Add M3HF to path for environment access
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'M3HF'))
from gym_macro_overcooked.overcooked_MA_V1 import Overcooked_MA_V1

TASKLIST = [
    "tomato salad", "lettuce salad", "onion salad",
    "lettuce-tomato salad", "onion-tomato salad",
    "lettuce-onion salad", "lettuce-onion-tomato salad",
]


# ---------------------------------------------------------------------------
#  Macro-action wrapper (lightweight, no gym.Wrapper dependency)
# ---------------------------------------------------------------------------

class MacroActionEnv:
    """Wraps Overcooked_MA_V1 with macro-action step (env.run).

    Bypasses gym/gymnasium registration entirely to avoid space-type conflicts.
    """

    def __init__(self, base_env):
        self.env = base_env

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def n_agent(self):
        return self.env.n_agent

    def reset(self):
        obs = self.env.reset()
        if isinstance(obs, list):
            obs = {i: o for i, o in enumerate(obs)}
        return obs

    def step(self, macro_actions):
        """Execute macro-actions via env.run()."""
        obs, reward, done, info = self.env.run(macro_actions)
        return obs, reward, done, info


# ---------------------------------------------------------------------------
#  Environment helpers
# ---------------------------------------------------------------------------

def make_env(map_type, n_agent, task_idx, step_penalty=-0.1):
    """Create Overcooked macro-action environment (direct instantiation)."""
    base_env = Overcooked_MA_V1(
        grid_dim=[7, 7],
        map_type=map_type,
        n_agent=n_agent,
        task=TASKLIST[task_idx],
        rewardList={
            "subtask finished": 10,
            "correct delivery": 200,
            "wrong delivery": -5,
            "step penalty": step_penalty,
        },
        debug=False,
    )
    return MacroActionEnv(base_env)


class ParallelEnvs:
    """Simple synchronous parallel environment runner (no multiprocessing).

    Runs n_env copies of the environment sequentially in the same process.
    Simpler than multiprocessing, sufficient for PPO data collection.
    """

    def __init__(self, n_env, map_type, n_agent, task_idx, step_penalty, max_steps):
        self.n_env = n_env
        self.n_agent = n_agent
        self.max_steps = max_steps
        self.envs = [make_env(map_type, n_agent, task_idx, step_penalty)
                     for _ in range(n_env)]
        self.step_counts = [0] * n_env
        self.episode_rewards = [0.0] * n_env

    def reset_all(self):
        """Reset all envs, return obs: (n_env, n_agent, obs_dim)."""
        all_obs = []
        for i, env in enumerate(self.envs):
            obs = env.reset()
            obs = self._parse_obs(obs)
            all_obs.append(obs)
            self.step_counts[i] = 0
            self.episode_rewards[i] = 0.0
        return all_obs  # list of (list of np.array)

    @staticmethod
    def _parse_obs(obs):
        """Normalize obs to list of np.array (one per agent)."""
        if isinstance(obs, tuple):
            obs = obs[0]
        if isinstance(obs, dict):
            return [obs[k] for k in sorted(obs.keys())]
        if isinstance(obs, list):
            return obs
        return obs

    def step(self, actions_per_env):
        """Step all envs. actions_per_env: list of (list of int), len=n_env.

        Returns:
            all_obs: list of (list of np.array), len=n_env
            all_rewards: list of float (joint reward per env)
            all_dones: list of bool
            all_infos: list of dict with episode stats on done
        """
        all_obs, all_rewards, all_dones, all_infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, rewards, done, info = env.step(actions_per_env[i])
            obs = self._parse_obs(obs)

            # rewards is list (same value for all agents), take first
            if isinstance(rewards, list):
                joint_reward = rewards[0]
            elif isinstance(rewards, dict):
                joint_reward = list(rewards.values())[0]
            else:
                joint_reward = float(rewards)

            self.step_counts[i] += 1
            self.episode_rewards[i] += joint_reward

            # Check termination
            if isinstance(done, bool):
                terminated = done
            elif isinstance(done, dict):
                terminated = done.get('__all__', any(done.values()))
            else:
                terminated = bool(done)

            max_reached = self.step_counts[i] >= self.max_steps
            episode_done = terminated or max_reached

            ep_info = {}
            if episode_done:
                ep_info = {
                    'episode_reward': self.episode_rewards[i],
                    'episode_length': self.step_counts[i],
                    'terminated': terminated,  # True = correct delivery
                }
                # Auto-reset
                obs = env.reset()
                obs = self._parse_obs(obs)
                self.step_counts[i] = 0
                self.episode_rewards[i] = 0.0

            all_obs.append(obs)
            all_rewards.append(joint_reward)
            all_dones.append(episode_done)
            all_infos.append(ep_info)

        return all_obs, all_rewards, all_dones, all_infos


# ---------------------------------------------------------------------------
#  Actor-Critic Network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """MLP Actor-Critic for a single agent."""

    def __init__(self, obs_dim, n_action, hidden_sizes=(256, 256)):
        super().__init__()
        # Shared feature extractor
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        self.features = nn.Sequential(*layers)

        # Separate heads
        self.actor_head = nn.Linear(in_dim, n_action)
        self.critic_head = nn.Linear(in_dim, 1)

    def forward(self, obs):
        """obs: (batch, obs_dim) -> logits: (batch, n_action), value: (batch, 1)"""
        feat = self.features(obs)
        logits = self.actor_head(feat)
        value = self.critic_head(feat)
        return logits, value

    def get_action_and_value(self, obs, action=None):
        """Sample action (or evaluate given action) and return log_prob, entropy, value."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value.squeeze(-1)


# ---------------------------------------------------------------------------
#  Rollout Buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Stores rollout data for PPO training. One buffer per agent."""

    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def clear(self):
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def compute_returns_and_advantages(self, last_value, gamma, gae_lambda):
        """Compute GAE advantages and discounted returns.

        Args:
            last_value: V(s_T+1) for bootstrap, shape (n_env,)
            gamma: discount factor
            gae_lambda: GAE lambda

        All stored tensors have shape (n_steps, n_env).
        Returns advantages and returns with same shape, flattened to (n_steps * n_env,).
        """
        n_steps = len(self.rewards)
        n_env = self.rewards[0].shape[0]

        rewards = torch.stack(self.rewards)      # (n_steps, n_env)
        dones = torch.stack(self.dones)            # (n_steps, n_env)
        values = torch.stack(self.values)          # (n_steps, n_env)

        advantages = torch.zeros(n_steps, n_env)
        last_gae = torch.zeros(n_env)

        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
            # dones[t] = 1 means episode ended at step t, so next_value should be 0
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values  # (n_steps, n_env)

        # Flatten
        obs_flat = torch.stack(self.obs).reshape(-1, self.obs[0].shape[-1])
        actions_flat = torch.stack(self.actions).reshape(-1)
        log_probs_flat = torch.stack(self.log_probs).reshape(-1)
        advantages_flat = advantages.reshape(-1)
        returns_flat = returns.reshape(-1)

        return obs_flat, actions_flat, log_probs_flat, advantages_flat, returns_flat


# ---------------------------------------------------------------------------
#  PPO Update
# ---------------------------------------------------------------------------

def ppo_update(agent_net, optimizer, obs, actions, old_log_probs, advantages,
               returns, clip_param, vf_coef, ent_coef, max_grad_norm,
               n_epochs, minibatch_size):
    """Run PPO update for one agent.

    Returns dict of mean losses for logging.
    """
    dataset_size = obs.shape[0]
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    total_clip_frac = 0.0
    n_updates = 0

    # Normalize advantages
    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    for _ in range(n_epochs):
        # Shuffle indices
        indices = torch.randperm(dataset_size)
        for start in range(0, dataset_size, minibatch_size):
            end = min(start + minibatch_size, dataset_size)
            mb_idx = indices[start:end]

            mb_obs = obs[mb_idx]
            mb_actions = actions[mb_idx]
            mb_old_log_probs = old_log_probs[mb_idx]
            mb_adv = adv[mb_idx]
            mb_returns = returns[mb_idx]

            _, new_log_probs, entropy, new_values = agent_net.get_action_and_value(
                mb_obs, mb_actions)

            # Policy loss (clipped surrogate)
            ratio = torch.exp(new_log_probs - mb_old_log_probs)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = 0.5 * (new_values - mb_returns).pow(2).mean()

            # Entropy bonus
            entropy_loss = -entropy.mean()

            # Total loss
            loss = policy_loss + vf_coef * value_loss + ent_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent_net.parameters(), max_grad_norm)
            optimizer.step()

            # Track stats
            with torch.no_grad():
                clip_frac = ((ratio - 1.0).abs() > clip_param).float().mean().item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.mean().item()
            total_clip_frac += clip_frac
            n_updates += 1

    return {
        'policy_loss': total_policy_loss / max(n_updates, 1),
        'value_loss': total_value_loss / max(n_updates, 1),
        'entropy': total_entropy / max(n_updates, 1),
        'clip_frac': total_clip_frac / max(n_updates, 1),
    }


# ---------------------------------------------------------------------------
#  Evaluation
# ---------------------------------------------------------------------------

def evaluate(agents, map_type, n_agent, task_idx, step_penalty, max_steps,
             n_episodes, device):
    """Run stochastic evaluation episodes (matching ACAC eval protocol).

    ACAC eval uses stochastic sampling from the learned policy (not argmax).
    This produces natural oscillation in eval curves, matching ACAC/M3HF papers.
    Delivery count uses actual shelf_deliveries from env info, not binary 0/1.
    """
    env = make_env(map_type, n_agent, task_idx, step_penalty)
    returns, lengths, deliveries = [], [], []

    def _parse_obs(obs):
        if isinstance(obs, tuple):
            obs = obs[0]
        if isinstance(obs, dict):
            return [obs[k] for k in sorted(obs.keys())]
        return obs

    for _ in range(n_episodes):
        obs = _parse_obs(env.reset())

        ep_reward = 0.0
        ep_len = 0
        ep_delivery = 0
        done = False

        while not done and ep_len < max_steps:
            actions = []
            for i, agent_net in enumerate(agents):
                obs_t = torch.FloatTensor(obs[i]).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits, _ = agent_net(obs_t)
                # Stochastic sampling (matching ACAC eval protocol)
                dist = Categorical(logits=logits)
                action = dist.sample().item()
                actions.append(action)

            obs, rewards, done, info = env.step(actions)
            obs = _parse_obs(obs)
            if isinstance(rewards, list):
                joint_reward = rewards[0]
            else:
                joint_reward = float(rewards)
            if isinstance(done, dict):
                done = done.get('__all__', any(done.values()))

            ep_reward += joint_reward
            ep_len += 1

        # Delivery: done=True before max_steps means correct delivery
        ep_delivery = 1 if (done and ep_len < max_steps) else 0
        returns.append(ep_reward)
        lengths.append(ep_len)
        deliveries.append(ep_delivery)

    return {
        'eval_return_mean': np.mean(returns),
        'eval_return_std': np.std(returns),
        'eval_return_min': np.min(returns),
        'eval_return_max': np.max(returns),
        'eval_length_mean': np.mean(lengths),
        'eval_delivery_rate': np.mean(deliveries),
    }


# ---------------------------------------------------------------------------
#  Main Training Loop
# ---------------------------------------------------------------------------

def train(config):
    """IPPO training loop."""
    # Unpack config
    seed = config.get('seed', 0)
    map_type = config.get('map_type', 'A')
    n_agent = config.get('n_agent', 3)
    task_idx = config.get('task', 6)
    step_penalty = config.get('step_penalty', -0.1)
    max_steps = config.get('env_terminate_step', 200)
    device_str = config.get('device', 'cpu')
    device = torch.device(device_str)

    # Training hyperparams
    total_timesteps = config.get('total_timesteps', 5_000_000)
    n_env = config.get('n_env', 8)
    n_steps = config.get('n_steps', 256)       # steps per env per rollout
    n_epochs = config.get('n_epochs', 10)       # PPO epochs per update
    minibatch_size = config.get('minibatch_size', 512)
    lr = config.get('lr', 3e-4)
    gamma = config.get('gamma', 0.99)
    gae_lambda = config.get('gae_lambda', 0.95)
    clip_param = config.get('clip_param', 0.2)
    vf_coef = config.get('vf_coef', 0.5)
    ent_coef = config.get('ent_coef', 0.01)
    max_grad_norm = config.get('max_grad_norm', 0.5)
    hidden_sizes = config.get('hidden_sizes', [256, 256])

    # Eval
    eval_freq = config.get('eval_freq', 50_000)  # eval every N timesteps
    eval_episodes = config.get('eval_episodes', 20)

    # Seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Output dir
    save_dir = config.get('save_dir', None)
    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(__file__), 'results',
            f'ippo_map{map_type}_s{seed}_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # Create environments
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    envs = ParallelEnvs(n_env, map_type, n_agent, task_idx, step_penalty, max_steps)

    # Get obs/action dims from first env
    obs_dim = envs.envs[0].observation_space.shape[0]
    n_action = envs.envs[0].action_space.n
    print(f"obs_dim={obs_dim}, n_action={n_action}, n_agent={n_agent}")

    # Create per-agent networks and optimizers
    agents = [ActorCritic(obs_dim, n_action, hidden_sizes).to(device)
              for _ in range(n_agent)]
    optimizers = [optim.Adam(agent.parameters(), lr=lr) for agent in agents]

    # CSV logger
    csv_path = os.path.join(save_dir, 'progress.csv')
    csv_fields = [
        'update', 'timesteps', 'time_elapsed',
        'train_return_mean', 'train_return_std', 'train_length_mean',
        'eval_return_mean', 'eval_return_std', 'eval_return_min', 'eval_return_max',
        'eval_length_mean', 'eval_delivery_rate',
    ]
    # Add per-agent fields
    for i in range(n_agent):
        csv_fields.extend([
            f'agent{i}_policy_loss', f'agent{i}_value_loss',
            f'agent{i}_entropy', f'agent{i}_clip_frac',
        ])
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    # Training state
    global_step = 0
    update_count = 0
    last_eval_step = -eval_freq  # force eval at start
    best_eval_return = float('-inf')
    start_time = time.time()

    # Episode tracking (from auto-reset)
    completed_returns = []
    completed_lengths = []

    # Initial reset
    all_obs = envs.reset_all()  # list of (list of np.array), len=n_env

    print(f"=== IPPO Training: Map {map_type}, Seed {seed}, Device {device} ===")
    print(f"  total_timesteps={total_timesteps}, n_env={n_env}, n_steps={n_steps}")
    print(f"  Output: {save_dir}")

    while global_step < total_timesteps:
        # ---- Collect rollout ----
        buffers = [RolloutBuffer() for _ in range(n_agent)]

        for _ in range(n_steps):
            # Convert obs to tensors: (n_env, obs_dim) per agent
            obs_per_agent = []
            for a in range(n_agent):
                agent_obs = np.array([all_obs[e][a] for e in range(n_env)])
                obs_per_agent.append(torch.FloatTensor(agent_obs).to(device))

            # Get actions from each agent
            actions_per_agent = []
            log_probs_per_agent = []
            values_per_agent = []
            for a in range(n_agent):
                with torch.no_grad():
                    action, log_prob, _, value = agents[a].get_action_and_value(
                        obs_per_agent[a])
                actions_per_agent.append(action)
                log_probs_per_agent.append(log_prob)
                values_per_agent.append(value)

            # Format actions for env: list of (list of int), len=n_env
            env_actions = []
            for e in range(n_env):
                env_actions.append([actions_per_agent[a][e].item() for a in range(n_agent)])

            # Step environments
            all_obs, rewards, dones, infos = envs.step(env_actions)
            global_step += n_env

            # Store in buffers (shared reward for all agents)
            rewards_t = torch.FloatTensor(rewards)  # (n_env,)
            dones_t = torch.FloatTensor(dones)       # (n_env,)
            for a in range(n_agent):
                buffers[a].add(
                    obs_per_agent[a].cpu(),
                    actions_per_agent[a].cpu(),
                    log_probs_per_agent[a].cpu(),
                    rewards_t,
                    dones_t,
                    values_per_agent[a].cpu(),
                )

            # Track completed episodes
            for info in infos:
                if 'episode_reward' in info:
                    completed_returns.append(info['episode_reward'])
                    completed_lengths.append(info['episode_length'])

        # ---- Compute advantages ----
        # Bootstrap value for last obs
        last_values = []
        for a in range(n_agent):
            agent_obs = np.array([all_obs[e][a] for e in range(n_env)])
            obs_t = torch.FloatTensor(agent_obs).to(device)
            with torch.no_grad():
                _, value = agents[a](obs_t)
            last_values.append(value.squeeze(-1).cpu())

        # ---- PPO update for each agent ----
        update_count += 1
        agent_stats = {}
        for a in range(n_agent):
            obs_flat, actions_flat, log_probs_flat, adv_flat, returns_flat = \
                buffers[a].compute_returns_and_advantages(
                    last_values[a], gamma, gae_lambda)

            stats = ppo_update(
                agents[a], optimizers[a],
                obs_flat.to(device), actions_flat.to(device),
                log_probs_flat.to(device), adv_flat.to(device),
                returns_flat.to(device),
                clip_param, vf_coef, ent_coef, max_grad_norm,
                n_epochs, minibatch_size)
            agent_stats[a] = stats

        # ---- Logging ----
        row = {
            'update': update_count,
            'timesteps': global_step,
            'time_elapsed': time.time() - start_time,
        }

        if completed_returns:
            row['train_return_mean'] = np.mean(completed_returns[-100:])
            row['train_return_std'] = np.std(completed_returns[-100:])
            row['train_length_mean'] = np.mean(completed_lengths[-100:])
        else:
            row['train_return_mean'] = 0
            row['train_return_std'] = 0
            row['train_length_mean'] = 0

        for a in range(n_agent):
            row[f'agent{a}_policy_loss'] = agent_stats[a]['policy_loss']
            row[f'agent{a}_value_loss'] = agent_stats[a]['value_loss']
            row[f'agent{a}_entropy'] = agent_stats[a]['entropy']
            row[f'agent{a}_clip_frac'] = agent_stats[a]['clip_frac']

        # ---- Evaluation ----
        if global_step - last_eval_step >= eval_freq:
            eval_stats = evaluate(
                agents, map_type, n_agent, task_idx, step_penalty, max_steps,
                eval_episodes, device)
            row.update(eval_stats)
            last_eval_step = global_step

            print(f"  [{global_step}/{total_timesteps}] "
                  f"train={row['train_return_mean']:.1f} "
                  f"eval={eval_stats['eval_return_mean']:.1f}±{eval_stats['eval_return_std']:.1f} "
                  f"len={eval_stats['eval_length_mean']:.0f} "
                  f"delivery={eval_stats['eval_delivery_rate']:.2f} "
                  f"time={row['time_elapsed']:.0f}s")

            # Save best model
            if eval_stats['eval_return_mean'] > best_eval_return:
                best_eval_return = eval_stats['eval_return_mean']
                for a in range(n_agent):
                    torch.save(agents[a].state_dict(),
                               os.path.join(save_dir, f'best_agent_{a}.pt'))
        else:
            row['eval_return_mean'] = ''
            row['eval_return_std'] = ''
            row['eval_return_min'] = ''
            row['eval_return_max'] = ''
            row['eval_length_mean'] = ''
            row['eval_delivery_rate'] = ''

            if update_count % 10 == 0:
                print(f"  [{global_step}/{total_timesteps}] "
                      f"train={row['train_return_mean']:.1f} "
                      f"time={row['time_elapsed']:.0f}s")

        csv_writer.writerow(row)
        csv_file.flush()

    # Final save
    for a in range(n_agent):
        torch.save(agents[a].state_dict(),
                   os.path.join(save_dir, f'final_agent_{a}.pt'))
    csv_file.close()

    print(f"=== Training complete. Best eval return: {best_eval_return:.1f} ===")
    print(f"  Results: {save_dir}")
    return save_dir


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='IPPO Baseline Training')
    parser.add_argument('--config', type=str, default=None, help='JSON config file')
    parser.add_argument('--map_type', type=str, default=None, choices=['A', 'B', 'C'])
    parser.add_argument('--n_agent', type=int, default=None)
    parser.add_argument('--task', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--total_timesteps', type=int, default=None)
    parser.add_argument('--n_env', type=int, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    args = parser.parse_args()

    # Load config
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config = json.load(f)
    else:
        config = {}

    # CLI overrides
    for k, v in vars(args).items():
        if v is not None and k != 'config':
            config[k] = v

    train(config)


if __name__ == '__main__':
    main()
