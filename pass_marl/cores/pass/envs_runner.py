"""
PASSEnvsRunner: Extended environment runner for PASS framework.

Inherits from ACAC's EnvsRunner. Key extensions:
- Goal state management (current_goals, pending_goals, current_reward_fns)
- Goal one-hot concatenation to observations
- R_LLM auxiliary reward fusion into j_r
- 15-field transition tuples (original 12 + goal_ids + j_r_env_orig + j_r_llm)
- Full _step rewrite to fix negative index bug and add SMC trigger logic
- Worker get_env_state command for StateTextualizer

CRITICAL: _step is fully rewritten (not super()._step()) because:
1. Parent uses env_return[-3] (mac_v) and env_return[-4] (terminate) with negative
   indexing. With 15-field transitions, [-3]=goal_ids, [-4]=j_r_llm — semantically wrong.
2. Inline reset needs goal one-hot concatenation to new obs.
"""

import numpy as np
import random
import torch
import torch.nn.functional as F
import time
from multiprocessing import Process, Pipe

from acac.acac_marl.cores.acac.envs_runner import EnvsRunner


def pass_worker(child, env, gamma, seed, worker_idx):
    """
    Extended worker function with get_env_state command.
    Identical to ACAC worker except for the added get_env_state command.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        while True:
            cmd, data = child.recv()
            if cmd == 'step':
                obs, reward, terminate, info = env.step(data)
                action = info['cur_mac']
                valid = info['mac_done']
                n_delivery += info.get("shelf_deliveries", 0)

                # accumulate reward of individual macro-action
                for idx, v in enumerate(valid):
                    if last_valid[idx]:
                        accu_rewards[idx] = reward[idx]
                        mac_act_step[idx] = 1
                        last_mac_start[idx] = 1
                    else:
                        mac_act_step[idx] += 1
                        accu_rewards[idx] = accu_rewards[idx] + gamma**(mac_act_step[idx]-1)*reward[idx]

                # accumulate reward of joint-macro-action
                if last_joint_valid:
                    accu_joint_reward = sum(reward)/env.n_agent
                    mac_joint_act_step = 1
                else:
                    mac_joint_act_step += 1
                    accu_joint_reward += gamma**(mac_joint_act_step-1)*sum(reward)/env.n_agent

                last_valid = valid
                last_joint_valid = max(valid)
                avail_actions = env.get_avail_actions()

                disc_r += gamma**step * sum(reward) / env.n_agent
                sum_r += sum(reward) / env.n_agent
                step += 1

                # send experience back
                child.send((last_obs,
                            last_mac_start,
                            action,
                            accu_rewards,
                            accu_joint_reward,
                            obs,
                            avail_actions,
                            terminate,
                            valid,
                            max(valid)))

                last_mac_start = [0] * env.n_agent
                last_obs = obs
            elif cmd == "render":
                child.send(env.render(mode="rgb_array"))

            elif cmd == 'get_info':
                info = {'r': sum_r, 'l': step, 'R': disc_r, 'n_delivery': n_delivery}
                child.send(info)

            elif cmd == 'reset':
                last_obs = env.reset()
                h_state = [None] * env.n_agent
                last_action = [-1] * env.n_agent
                last_valid = [1.0] * env.n_agent
                last_mac_start = [0] * env.n_agent
                last_joint_valid = 1
                accu_rewards = [0.0] * env.n_agent
                accu_joint_reward = 0.0
                mac_act_step = [0] * env.n_agent
                mac_joint_act_step = 0
                avail_actions = env.get_avail_actions()
                step = 0
                disc_r = 0.0
                sum_r = 0.0
                n_delivery = 0

                child.send((last_obs, h_state, last_action, last_valid, avail_actions))

            elif cmd == 'get_env_state':
                # PASS extension: return serialized environment state for StateTextualizer
                state_dict = {
                    'agents': [
                        {
                            'x': a.x, 'y': a.y,
                            'holding': str(a.holding) if a.holding else None,
                            'macro_action_done': env.macroAgent[i].cur_macro_action_done
                        }
                        for i, a in enumerate(env.env.agent)
                    ],
                    'items': [
                        {
                            'type': type(item).__name__,
                            'x': item.x, 'y': item.y,
                            'chopped': getattr(item, 'cur_chopped_times', None),
                            'required': getattr(item, 'required_chopped_times', None),
                        }
                        for item in env.env.itemList
                    ],
                    'step': step,
                    'n_delivery': n_delivery,
                    'task': env.env.task,
                }
                child.send(state_dict)

            elif cmd == 'close':
                child.close()
                break
            elif cmd == 'get_rand_states':
                rand_states = {'random_state': random.getstate(),
                               'np_random_state': np.random.get_state()}
                child.send(rand_states)
            elif cmd == 'load_rand_states':
                random.setstate(data['random_state'])
                np.random.set_state(data['np_random_state'])
            else:
                raise NotImplementedError

    except KeyboardInterrupt:
        print('PASSEnvRunner worker: caught keyboard interrupt')
    except Exception as e:
        print('PASSEnvRunner worker: uncaught worker exception')
        raise


class PASSEnvsRunner(EnvsRunner):
    """
    Extended environment runner for PASS framework.

    Adds goal state management, goal one-hot obs concatenation,
    R_LLM reward fusion, and SMC trigger logic.
    """

    def __init__(self, env, n_envs, controller, memory, env_terminate_step,
                 gamma, seed, obs_last_action=False, trace_len=200,
                 parallel=True, smc=None, goal_space=None, n_goal_types=0,
                 smc_trigger_mode="episode_start+periodic",
                 smc_periodic_steps=30, goal_source="smc"):
        # Store PASS-specific params before super().__init__ spawns workers
        self.smc = smc
        self.goal_space = goal_space
        self.n_goal_types = n_goal_types
        self.smc_trigger_mode = smc_trigger_mode
        self.smc_periodic_steps = smc_periodic_steps
        self.goal_source = goal_source  # "smc" | "random" | "none"

        # We need to override the worker function, so we override __init__
        # to use pass_worker instead of the default worker.
        # We replicate the parent __init__ but swap the worker function.
        self.env = env
        self.max_epi_step = env_terminate_step
        self.n_envs = n_envs
        self.n_agent = env.n_agent
        self.trace_len = trace_len
        self.parallel = parallel
        self.batch_idx = 0
        self.controller = controller
        self.parents, self.children = [list(i) for i in zip(*[Pipe() for _ in range(n_envs)])]
        # Use pass_worker instead of worker
        self.envs = [Process(target=pass_worker, args=(child, env, gamma, seed+idx, idx))
                     for idx, child in enumerate(self.children)]
        self.memory = memory
        self.obs_last_action = obs_last_action
        self.episodes = [[] for _ in range(n_envs)]
        self.frames = [[] for _ in range(n_envs)]

        # Train/eval statistics (same as parent)
        self.train_returns = []
        self.train_disc_returns = []
        self.train_epi_len = []
        self.train_returns_new = []
        self.train_disc_returns_new = []
        self.train_epi_len_new = []
        self.train_n_delivery_new = []
        self.train_len_macro_actions_new = [[] for _ in range(self.n_agent)]

        self.eval_returns = []
        self.eval_disc_returns = []
        self.eval_epi_len = []
        self.eval_returns_new = []
        self.eval_disc_returns_new = []
        self.eval_epi_len_new = []
        self.eval_n_delivery_new = []
        self.eval_len_macro_actions_new = [[] for _ in range(self.n_agent)]

        self.macro_actions = [[] for _ in range(self.n_agent)]
        self.obs_history = None
        self.time_seq = None

        # Start worker processes
        for env in self.envs:
            env.daemon = True
            env.start()
        for child in self.children:
            child.close()

        # --- PASS-specific state ---
        # Per env × per agent current goal_id (0 = NONE)
        self.current_goals = [[0] * self.n_agent for _ in range(n_envs)]
        # Per env current reward function (callable or None)
        self.current_reward_fns = [None] * n_envs
        # Pending goals buffer (updated when agent finishes macro-action)
        self.pending_goals = [[None] * self.n_agent for _ in range(n_envs)]
        # Joint macro-step counter for periodic SMC trigger
        self.joint_macro_step_count = [0] * n_envs

    # ------------------------------------------------------------------ #
    #  Goal helpers                                                       #
    # ------------------------------------------------------------------ #

    def _make_goal_onehot(self, env_idx):
        """Generate per-agent goal one-hot vectors for a given env."""
        onehots = []
        for agent_idx in range(self.n_agent):
            oh = torch.zeros(1, self.n_goal_types)
            gid = self.current_goals[env_idx][agent_idx]
            if gid > 0:  # 0 = NONE → all zeros
                oh[0, gid] = 1.0
            onehots.append(oh)
        return onehots

    def _concat_goal_to_obs(self, obs_list, env_idx):
        """Concatenate goal one-hot to a list of per-agent obs tensors."""
        if self.n_goal_types <= 0:
            return obs_list
        goal_oh = self._make_goal_onehot(env_idx)
        return [torch.cat([o, g], dim=-1) for o, g in zip(obs_list, goal_oh)]

    def _concat_zero_goal_to_obs(self, obs_list):
        """Concatenate zero goal one-hot (for reset / NONE goal)."""
        if self.n_goal_types <= 0:
            return obs_list
        zero_goal = torch.zeros(1, self.n_goal_types)
        return [torch.cat([o, zero_goal], dim=-1) for o in obs_list]

    def _assign_goals_from_smc(self, env_idx, global_obs=None):
        """Call SMC to generate goals and reward_fn, update state."""
        if self.smc is None:
            return
        # Get env state from worker (only env_idx=0 for multi-env)
        self.parents[env_idx].send(("get_env_state", None))
        env_state = self.parents[env_idx].recv()

        goal_ids, reward_fn = self.smc.generate_goals(
            global_obs=global_obs,
            env_state=env_state,
            n_agent=self.n_agent,
        )
        # Apply to all envs (shared goal strategy)
        for eidx in range(self.n_envs):
            for aidx in range(self.n_agent):
                self.pending_goals[eidx][aidx] = goal_ids[aidx]
            self.current_reward_fns[eidx] = reward_fn

    def _assign_random_goals(self, env_idx=None):
        """Assign random goal_ids. If env_idx given, only that env; else all."""
        if self.goal_space is None:
            return
        envs = range(self.n_envs) if env_idx is None else [env_idx]
        for eidx in envs:
            for aidx in range(self.n_agent):
                # Random goal from 1..n_types-1 (exclude NONE=0)
                gid = random.randint(1, self.n_goal_types - 1)
                self.current_goals[eidx][aidx] = gid

    def _reset_goal_state(self, env_idx):
        """Reset goal state for a given env (on episode boundary)."""
        self.current_goals[env_idx] = [0] * self.n_agent
        self.pending_goals[env_idx] = [None] * self.n_agent
        self.current_reward_fns[env_idx] = None
        self.joint_macro_step_count[env_idx] = 0

    def _apply_pending_goals(self, env_idx, mac_valid):
        """Apply pending goals for agents that just finished a macro-action."""
        for aidx in range(self.n_agent):
            if mac_valid[aidx] and self.pending_goals[env_idx][aidx] is not None:
                self.current_goals[env_idx][aidx] = self.pending_goals[env_idx][aidx]
                self.pending_goals[env_idx][aidx] = None

    # ------------------------------------------------------------------ #
    #  _reset override                                                    #
    # ------------------------------------------------------------------ #

    def _reset(self):
        # Send reset to all workers
        for parent in self.parents:
            parent.send(("reset", None))

        self.last_obses, self.h_states, self.last_actions, self.last_valids, self.avail_actions = \
            [list(i) for i in zip(*[parent.recv() for parent in self.parents])]
        self.last_obses = [self.obs_to_tensor(obs) for obs in self.last_obses]
        assert all([_h is None for h in self.h_states for _h in h])

        self.h_states = torch.zeros(self.n_envs, self.n_agent,
                                    self.controller.a_rnn_layer_size).to(self.controller.device)

        self.obs_history = [[[] for _ in range(self.n_agent)] for _ in range(len(self.parents))]
        self.time_seq = [[[] for _ in range(self.n_agent)] for _ in range(len(self.parents))]
        self.step_count = [0] * self.n_envs

        self.last_actions = [self.action_to_tensor(a) for a in self.last_actions]
        if self.obs_last_action:
            self.last_obses = [self.rebuild_obs(self.env, obs, a)
                               for obs, a in zip(self.last_obses, self.last_actions)]

        # PASS: concatenate zero goal one-hot to initial obs (32 → 42 dim)
        if self.n_goal_types > 0:
            self.last_obses = [self._concat_zero_goal_to_obs(obs) for obs in self.last_obses]

        # Build obs_history with correct (42-dim) obs
        for i in range(len(self.parents)):
            self._construct_obs_history(self.last_obses[i], self.last_valids[i], i)

        self.last_valids = [self.mac_done_to_tensor(mac_done) for mac_done in self.last_valids]
        self.avail_actions = [self.avail_action_to_tensor(aa) for aa in self.avail_actions]

        self.n_epi_count = 0
        self.macro_step_count = [[0] * self.n_agent for _ in range(self.n_envs)]
        self.episodes = [[] for _ in range(self.n_envs)]

        # PASS: reset goal state for all envs
        for eidx in range(self.n_envs):
            self._reset_goal_state(eidx)

        # PASS: assign initial goals if applicable
        if self.goal_source == "smc" and self.smc is not None:
            if self.smc.should_trigger("episode_start", episode_start=True):
                self._assign_goals_from_smc(env_idx=0)
                # Immediately apply pending → current (episode start)
                for eidx in range(self.n_envs):
                    for aidx in range(self.n_agent):
                        if self.pending_goals[eidx][aidx] is not None:
                            self.current_goals[eidx][aidx] = self.pending_goals[eidx][aidx]
                            self.pending_goals[eidx][aidx] = None
                # Re-concat goal one-hot with actual goals
                if self.n_goal_types > 0:
                    for eidx in range(self.n_envs):
                        # Strip old zero goal, concat new goal
                        base_obs = [o[:, :o.shape[1] - self.n_goal_types] for o in self.last_obses[eidx]]
                        self.last_obses[eidx] = self._concat_goal_to_obs(base_obs, eidx)
                        # Rebuild obs_history
                        self.obs_history[eidx] = [[] for _ in range(self.n_agent)]
                        self.time_seq[eidx] = [[] for _ in range(self.n_agent)]
                        self._construct_obs_history(self.last_obses[eidx], self.last_valids[eidx], eidx)
        elif self.goal_source == "random":
            self._assign_random_goals()
            if self.n_goal_types > 0:
                for eidx in range(self.n_envs):
                    base_obs = [o[:, :o.shape[1] - self.n_goal_types] for o in self.last_obses[eidx]]
                    self.last_obses[eidx] = self._concat_goal_to_obs(base_obs, eidx)
                    self.obs_history[eidx] = [[] for _ in range(self.n_agent)]
                    self.time_seq[eidx] = [[] for _ in range(self.n_agent)]
                    self._construct_obs_history(self.last_obses[eidx], self.last_valids[eidx], eidx)

    # ------------------------------------------------------------------ #
    #  _step full rewrite                                                 #
    # ------------------------------------------------------------------ #

    def _step(self, eps=0.0, test_mode=False, render=False):
        """
        Full rewrite of EnvsRunner._step.

        Cannot call super()._step() because:
        1. Parent uses env_return[-3] (mac_v) and env_return[-4] (terminate)
           which break with 15-field transitions.
        2. Inline reset needs goal one-hot concatenation.

        All negative indices replaced with positive indices:
        - env_return[8]  = terminate
        - env_return[9]  = mac_v (per-agent)
        - env_return[6]  = next_obs
        - env_return[7]  = next_avail_actions
        """
        history, masking, time_seq = self._obs_history_to_tensor()
        actions, self.h_states = self.controller.select_action(
            self.last_obses,
            self.h_states,
            self.last_valids,
            self.avail_actions,
            eps=eps,
            test_mode=test_mode,
            obs_history=history,
            attn_mask=masking,
            time_seq=time_seq)

        for env_idx, parent in enumerate(self.parents):
            for agent_idx, action in enumerate(actions[env_idx]):
                if action >= 0:
                    self.macro_actions[agent_idx].append(action)
                    self.macro_step_count[env_idx][agent_idx] += 1
            parent.send(("step", actions[env_idx]))
            self.step_count[env_idx] += 1

        # Collect envs' returns
        for idx, parent in enumerate(self.parents):
            env_return = parent.recv()
            env_return = self._exp_to_tensor(idx, env_return, eps)
            self.episodes[idx].append(env_return)

            # Use POSITIVE indices (not negative) for 15-field transition
            self.last_obses[idx] = env_return[6]   # next_obs (already 42-dim)
            self.avail_actions[idx] = env_return[7] # next_avail_actions
            self.last_valids[idx] = env_return[9]   # mac_v (positive index)

            self._construct_obs_history(self.last_obses[idx], self.last_valids[idx], idx)

            if self.obs_last_action and sum(self.last_valids[idx]) > 0:
                for nth in range(self.n_agent):
                    if self.last_valids[idx][nth]:
                        self.last_actions[idx][nth] = env_return[3][nth]

            # PASS: apply pending goals for agents that finished macro-action
            mac_v_list = env_return[9]  # List[tensor(1,1) bool]
            mac_v_bools = [v.item() for v in mac_v_list]
            old_goals = list(self.current_goals[idx])  # snapshot before update
            self._apply_pending_goals(idx, mac_v_bools)

            # If any goal changed, update last_obses AND obs_history to reflect
            # new goal one-hot so that next select_action sees the correct goal.
            # BUG-2 fix: also update the last obs_history entry, because
            # select_action reads obs_history[:, [idx], -1], not last_obses.
            if self.n_goal_types > 0 and self.current_goals[idx] != old_goals:
                base_obs = [o[:, :o.shape[1] - self.n_goal_types]
                            for o in self.last_obses[idx]]
                self.last_obses[idx] = self._concat_goal_to_obs(base_obs, idx)
                # Update the last entry in obs_history for agents whose goal changed
                for aidx in range(self.n_agent):
                    if (self.obs_history[idx][aidx]
                            and self.current_goals[idx][aidx] != old_goals[aidx]):
                        old_entry = self.obs_history[idx][aidx][-1]
                        base_entry = old_entry[:, :old_entry.shape[1] - self.n_goal_types]
                        oh = torch.zeros(1, self.n_goal_types)
                        gid = self.current_goals[idx][aidx]
                        if gid > 0:
                            oh[0, gid] = 1.0
                        self.obs_history[idx][aidx][-1] = torch.cat([base_entry, oh], dim=-1)

            # PASS: track joint macro-steps for periodic SMC trigger
            j_mac_v = env_return[10]  # joint_mac_valid tensor(1,1)
            if j_mac_v.item():
                self.joint_macro_step_count[idx] += 1

            # Check if episode is done (use POSITIVE index: env_return[8] = terminate)
            terminate = env_return[8]  # tensor(1,1)
            if terminate[0].item() or self.step_count[idx] == self.max_epi_step:
                self.n_epi_count += 1

                # Collect return info
                parent.send(("get_info", None))
                info = parent.recv()
                if not test_mode:
                    self.memory.scenario_cache += self.episodes[idx]
                    self.memory.flush_buf_cache()
                    self.train_returns.append(info['r'])
                    self.train_disc_returns.append(info['R'])
                    self.train_epi_len.append(info['l'])
                    self.train_returns_new.append(info['r'])
                    self.train_disc_returns_new.append(info['R'])
                    self.train_epi_len_new.append(info['l'])
                    self.train_n_delivery_new.append(info['n_delivery'])
                    for agent_idx in range(self.n_agent):
                        self.train_len_macro_actions_new[agent_idx].append(
                            self.macro_step_count[idx][agent_idx])
                else:
                    self.eval_returns.append(info['r'])
                    self.eval_disc_returns.append(info['R'])
                    self.eval_epi_len.append(info['l'])
                    self.eval_returns_new.append(info['r'])
                    self.eval_disc_returns_new.append(info['R'])
                    self.eval_epi_len_new.append(info['l'])
                    self.eval_n_delivery_new.append(info['n_delivery'])
                    for agent_idx in range(self.n_agent):
                        self.eval_len_macro_actions_new[agent_idx].append(
                            self.macro_step_count[idx][agent_idx])

                # Inline reset: immediately start a new episode
                parent.send(("reset", None))
                self.last_obses[idx], h_states, self.last_actions[idx], \
                    self.last_valids[idx], self.avail_actions[idx] = parent.recv()
                assert all([h is None for h in h_states])

                self.h_states[idx] = torch.zeros(
                    self.n_agent, self.controller.a_rnn_layer_size
                ).to(self.controller.device)

                self.last_obses[idx] = self.obs_to_tensor(self.last_obses[idx])
                self.last_actions[idx] = self.action_to_tensor(self.last_actions[idx])
                if self.obs_last_action:
                    self.last_obses[idx] = self.rebuild_obs(
                        self.env, self.last_obses[idx], self.last_actions[idx])

                # PASS: concat goal one-hot to new obs (32 → 42 dim)
                if self.n_goal_types > 0:
                    self.last_obses[idx] = self._concat_zero_goal_to_obs(self.last_obses[idx])

                self.last_valids[idx] = self.mac_done_to_tensor(self.last_valids[idx])
                self.avail_actions[idx] = self.avail_action_to_tensor(self.avail_actions[idx])
                self.episodes[idx] = []
                self.step_count[idx] = 0
                self.macro_step_count[idx] = [0] * self.n_agent

                # Rebuild obs_history with 42-dim obs
                self.obs_history[idx] = [[] for _ in range(self.n_agent)]
                self.time_seq[idx] = [[] for _ in range(self.n_agent)]
                self._construct_obs_history(self.last_obses[idx], self.last_valids[idx], idx)

                # PASS: reset goal state for this env
                self._reset_goal_state(idx)

                # PASS: assign goals for new episode
                if self.goal_source == "smc" and self.smc is not None:
                    if self.smc.should_trigger("episode_start", episode_start=True):
                        self._assign_goals_from_smc(env_idx=idx)
                        # Only apply pending goals for the env that just reset.
                        # Other envs' pending_goals will be applied naturally when
                        # their agents finish macro-actions (_apply_pending_goals).
                        for aidx in range(self.n_agent):
                            if self.pending_goals[idx][aidx] is not None:
                                self.current_goals[idx][aidx] = self.pending_goals[idx][aidx]
                                self.pending_goals[idx][aidx] = None
                        # Re-concat goal one-hot for the reset env only
                        if self.n_goal_types > 0:
                            base_obs = [o[:, :o.shape[1] - self.n_goal_types]
                                        for o in self.last_obses[idx]]
                            self.last_obses[idx] = self._concat_goal_to_obs(base_obs, idx)
                            self.obs_history[idx] = [[] for _ in range(self.n_agent)]
                            self.time_seq[idx] = [[] for _ in range(self.n_agent)]
                            self._construct_obs_history(
                                self.last_obses[idx], self.last_valids[idx], idx)
                elif self.goal_source == "random":
                    self._assign_random_goals(env_idx=idx)
                    if self.n_goal_types > 0:
                        base_obs = [o[:, :o.shape[1] - self.n_goal_types]
                                    for o in self.last_obses[idx]]
                        self.last_obses[idx] = self._concat_goal_to_obs(base_obs, idx)
                        self.obs_history[idx] = [[] for _ in range(self.n_agent)]
                        self.time_seq[idx] = [[] for _ in range(self.n_agent)]
                        self._construct_obs_history(
                            self.last_obses[idx], self.last_valids[idx], idx)

        # PASS: periodic SMC trigger (after processing all envs for this step)
        if (self.goal_source == "smc" and self.smc is not None
                and "periodic" in self.smc_trigger_mode):
            # Check if env_idx=0 has reached the periodic trigger threshold
            if (self.joint_macro_step_count[0] > 0
                    and self.joint_macro_step_count[0] % self.smc_periodic_steps == 0):
                if self.smc.should_trigger("periodic",
                                           step_count=self.joint_macro_step_count[0]):
                    self._assign_goals_from_smc(env_idx=0)

    # ------------------------------------------------------------------ #
    #  _exp_to_tensor override                                            #
    # ------------------------------------------------------------------ #

    def _exp_to_tensor(self, env_idx, exp, eps):
        """
        Convert raw experience to tensor, extending to 15-field transition.

        Returns 15-field tuple:
        (last_obs, mac_start, avail_act, action, reward, j_r_total,
         next_obs, next_avail_act, terminate, mac_v, j_mac_v, exp_v,
         goal_ids, j_r_env_orig, j_r_llm)
        """
        # Call parent to get base 12-field transition
        base = super()._exp_to_tensor(env_idx, exp, eps)
        # base = (last_obs, mac_start, avail_act, action, reward, j_r,
        #         next_obs, next_avail_act, terminate, mac_v, j_mac_v, exp_v)

        last_obs = base[0]    # List[tensor(1, obs_dim)] per agent
        j_r = base[5]         # tensor(1, 1)
        next_obs = base[6]    # List[tensor(1, obs_dim)] per agent

        # Concatenate goal one-hot to obs
        if self.n_goal_types > 0:
            goal_oh = self._make_goal_onehot(env_idx)
            last_obs_with_goal = [torch.cat([o, g], dim=-1) for o, g in zip(last_obs, goal_oh)]
            next_obs_with_goal = [torch.cat([o, g], dim=-1) for o, g in zip(next_obs, goal_oh)]
        else:
            last_obs_with_goal = last_obs
            next_obs_with_goal = next_obs

        # Compute R_LLM and fuse into j_r
        j_r_env_orig = j_r.clone()
        r_llm_val = 0.0
        reward_fn = self.current_reward_fns[env_idx]
        if reward_fn is not None and self.smc is not None:
            try:
                r_llm_val = reward_fn(exp[0], exp[2])  # (raw_obs, raw_actions)
                if not isinstance(r_llm_val, (int, float)):
                    r_llm_val = float(r_llm_val)
            except Exception:
                r_llm_val = 0.0
        j_r_llm = torch.tensor(r_llm_val).float().view(1, -1)

        # Fuse: j_r_total = j_r + lambda_llm * r_llm
        lambda_llm = self.smc.lambda_llm if self.smc is not None else 0.0
        j_r_total = j_r + lambda_llm * j_r_llm

        # Goal IDs for pseudo-termination detection
        goal_ids = [torch.tensor(self.current_goals[env_idx][i]).view(1, -1)
                    for i in range(self.n_agent)]

        # Build 15-field transition
        return (last_obs_with_goal,  # 0: obs (42-dim)
                base[1],             # 1: mac_start
                base[2],             # 2: avail_act
                base[3],             # 3: action
                base[4],             # 4: reward
                j_r_total,           # 5: joint_reward (fused)
                next_obs_with_goal,  # 6: next_obs (42-dim)
                base[7],             # 7: next_avail_act
                base[8],             # 8: terminate
                base[9],             # 9: mac_v
                base[10],            # 10: j_mac_v
                base[11],            # 11: exp_v
                goal_ids,            # 12: goal_ids
                j_r_env_orig,        # 13: j_r_env_orig
                j_r_llm)            # 14: j_r_llm
