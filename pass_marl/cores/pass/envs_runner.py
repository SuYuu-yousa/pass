"""
PASSEnvsRunner v3: Subtask-hint augmented environment runner.

Key differences from v2:
- No goal one-hot, no reward shaping, no lambda_llm, no 15-field transitions
- SubtaskPlanner generates subtask sequences at episode start
- obs = env_obs(32) + all_agent_subtask_hints(n_agent) + my_progress(1)
- Standard 12-field transitions (same as base ACAC)
- Subtask advances when agent's macro-action completes (mac_done)
"""

import numpy as np
import random
import torch
from multiprocessing import Process, Pipe

from acac.acac_marl.cores.acac.envs_runner import EnvsRunner


def pass_worker(child, env, gamma, seed, worker_idx):
    """Worker with get_env_state command for SubtaskPlanner."""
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

                for idx, v in enumerate(valid):
                    if last_valid[idx]:
                        accu_rewards[idx] = reward[idx]
                        mac_act_step[idx] = 1
                        last_mac_start[idx] = 1
                    else:
                        mac_act_step[idx] += 1
                        accu_rewards[idx] = (accu_rewards[idx]
                                             + gamma ** (mac_act_step[idx] - 1) * reward[idx])

                if last_joint_valid:
                    accu_joint_reward = sum(reward) / env.n_agent
                    mac_joint_act_step = 1
                else:
                    mac_joint_act_step += 1
                    accu_joint_reward += (gamma ** (mac_joint_act_step - 1)
                                          * sum(reward) / env.n_agent)

                last_valid = valid
                last_joint_valid = max(valid)
                avail_actions = env.get_avail_actions()

                disc_r += gamma ** step * sum(reward) / env.n_agent
                sum_r += sum(reward) / env.n_agent
                step += 1

                child.send((last_obs, last_mac_start, action,
                            accu_rewards, accu_joint_reward,
                            obs, avail_actions, terminate, valid, max(valid)))

                last_mac_start = [0] * env.n_agent
                last_obs = obs

            elif cmd == "render":
                child.send(env.render(mode="rgb_array"))

            elif cmd == 'get_info':
                info = {'r': sum_r, 'l': step, 'R': disc_r,
                        'n_delivery': n_delivery}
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
                child.send((last_obs, h_state, last_action,
                            last_valid, avail_actions))

            elif cmd == 'get_env_state':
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
    PASS v3 environment runner with subtask hint augmentation.

    obs encoding per agent:
        [env_obs(32), agent_0_subtask_hint, agent_1_subtask_hint, ..., my_progress]
        where subtask_hint = current_subtask_id / n_action (normalized to [0,1])
        and progress = current_step_in_sequence / sequence_length

    n_subtask_dims = n_agent + 1
    """

    def __init__(self, env, n_envs, controller, memory, env_terminate_step,
                 gamma, seed, obs_last_action=False, trace_len=200,
                 parallel=True, subtask_planner=None):
        # Store before super().__init__ spawns workers
        self.subtask_planner = subtask_planner
        self.n_action = env.n_action[0]  # all agents share same action space

        # Replicate parent __init__ but use pass_worker
        self.env = env
        self.max_epi_step = env_terminate_step
        self.n_envs = n_envs
        self.n_agent = env.n_agent
        self.trace_len = trace_len
        self.parallel = parallel
        self.batch_idx = 0
        self.controller = controller
        self.parents, self.children = [list(i) for i in
                                       zip(*[Pipe() for _ in range(n_envs)])]
        self.envs = [Process(target=pass_worker,
                             args=(child, env, gamma, seed + idx, idx))
                     for idx, child in enumerate(self.children)]
        self.memory = memory
        self.obs_last_action = obs_last_action
        self.episodes = [[] for _ in range(n_envs)]
        self.frames = [[] for _ in range(n_envs)]

        # Stats (same as parent)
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

        for env_proc in self.envs:
            env_proc.daemon = True
            env_proc.start()
        for child in self.children:
            child.close()

        # --- Subtask state per env ---
        # plans[env_idx] = {agent_id: [subtask_id, ...]}
        self.plans = [None] * n_envs
        # progress[env_idx][agent_idx] = current index in subtask sequence
        self.progress = [[0] * self.n_agent for _ in range(n_envs)]

    # ------------------------------------------------------------------ #
    #  Subtask hint helpers                                               #
    # ------------------------------------------------------------------ #

    def _get_subtask_hints(self, env_idx, agent_idx):
        """Build subtask hint vector for one agent: [all_hints..., my_progress].

        Returns tensor of shape (1, n_agent + 1).
        """
        hints = []
        plan = self.plans[env_idx]
        for aidx in range(self.n_agent):
            if plan is not None and aidx in plan:
                seq = plan[aidx]
                prog = self.progress[env_idx][aidx]
                subtask_id = seq[prog] if prog < len(seq) else 0
                # Normalize to [0, 1]
                hints.append(subtask_id / self.n_action)
            else:
                hints.append(0.0)

        # My progress: fraction of sequence completed
        if plan is not None and agent_idx in plan:
            seq_len = len(plan[agent_idx])
            my_prog = self.progress[env_idx][agent_idx] / max(seq_len, 1)
        else:
            my_prog = 0.0
        hints.append(my_prog)

        return torch.tensor(hints, dtype=torch.float32).view(1, -1)

    def _augment_obs(self, obs_list, env_idx):
        """Concatenate subtask hints to each agent's obs."""
        if self.subtask_planner is None:
            return obs_list
        augmented = []
        for aidx, obs in enumerate(obs_list):
            hint = self._get_subtask_hints(env_idx, aidx)
            augmented.append(torch.cat([obs, hint], dim=-1))
        return augmented

    def _init_plan(self, env_idx):
        """Generate subtask plan for an env (episode start)."""
        if self.subtask_planner is None:
            self.plans[env_idx] = None
            return
        # Try to get env_state for state-aware planning
        try:
            self.parents[env_idx].send(("get_env_state", None))
            env_state = self.parents[env_idx].recv()
        except Exception:
            env_state = None
        self.plans[env_idx] = self.subtask_planner.plan(env_state, self.n_agent)
        self.progress[env_idx] = [0] * self.n_agent

    def _advance_subtask(self, env_idx, mac_valid_bools):
        """Advance subtask progress for agents that finished a macro-action."""
        if self.plans[env_idx] is None:
            return
        for aidx in range(self.n_agent):
            if mac_valid_bools[aidx]:
                plan = self.plans[env_idx]
                if aidx in plan:
                    seq = plan[aidx]
                    if self.progress[env_idx][aidx] < len(seq):
                        self.progress[env_idx][aidx] += 1


    # ------------------------------------------------------------------ #
    #  _reset override                                                    #
    # ------------------------------------------------------------------ #

    def _reset(self):
        for parent in self.parents:
            parent.send(("reset", None))

        self.last_obses, self.h_states, self.last_actions, \
            self.last_valids, self.avail_actions = \
            [list(i) for i in zip(*[parent.recv() for parent in self.parents])]
        self.last_obses = [self.obs_to_tensor(obs) for obs in self.last_obses]
        assert all([_h is None for h in self.h_states for _h in h])

        self.h_states = torch.zeros(
            self.n_envs, self.n_agent, self.controller.a_rnn_layer_size
        ).to(self.controller.device)

        self.obs_history = [[[] for _ in range(self.n_agent)]
                            for _ in range(self.n_envs)]
        self.time_seq = [[[] for _ in range(self.n_agent)]
                         for _ in range(self.n_envs)]
        self.step_count = [0] * self.n_envs

        self.last_actions = [self.action_to_tensor(a) for a in self.last_actions]
        if self.obs_last_action:
            self.last_obses = [self.rebuild_obs(self.env, obs, a)
                               for obs, a in zip(self.last_obses, self.last_actions)]

        # Generate subtask plans and augment obs
        for eidx in range(self.n_envs):
            self._init_plan(eidx)
            self.last_obses[eidx] = self._augment_obs(self.last_obses[eidx], eidx)

        for i in range(self.n_envs):
            self._construct_obs_history(self.last_obses[i], self.last_valids[i], i)

        self.last_valids = [self.mac_done_to_tensor(v) for v in self.last_valids]
        self.avail_actions = [self.avail_action_to_tensor(aa)
                              for aa in self.avail_actions]

        self.n_epi_count = 0
        self.macro_step_count = [[0] * self.n_agent for _ in range(self.n_envs)]
        self.episodes = [[] for _ in range(self.n_envs)]

    # ------------------------------------------------------------------ #
    #  _step override                                                     #
    # ------------------------------------------------------------------ #

    def _step(self, eps=0.0, test_mode=False, render=False):
        history, masking, time_seq = self._obs_history_to_tensor()
        actions, self.h_states = self.controller.select_action(
            self.last_obses, self.h_states, self.last_valids,
            self.avail_actions, eps=eps, test_mode=test_mode,
            obs_history=history, attn_mask=masking, time_seq=time_seq)

        for env_idx, parent in enumerate(self.parents):
            for agent_idx, action in enumerate(actions[env_idx]):
                if action >= 0:
                    self.macro_actions[agent_idx].append(action)
                    self.macro_step_count[env_idx][agent_idx] += 1
            parent.send(("step", actions[env_idx]))
            self.step_count[env_idx] += 1

        for idx, parent in enumerate(self.parents):
            env_return = parent.recv()
            env_return = self._exp_to_tensor(idx, env_return, eps)
            self.episodes[idx].append(env_return)

            # Standard 12-field: use negative indices like base ACAC
            self.last_obses[idx] = env_return[6]    # next_obs (augmented)
            self.avail_actions[idx] = env_return[7]  # next_avail_actions
            mac_v = env_return[-3]                   # mac_valid list
            self.last_valids[idx] = mac_v

            self._construct_obs_history(self.last_obses[idx],
                                        self.last_valids[idx], idx)

            if self.obs_last_action and sum(self.last_valids[idx]) > 0:
                for nth in range(self.n_agent):
                    if self.last_valids[idx][nth]:
                        self.last_actions[idx][nth] = env_return[3][nth]

            # Advance subtask on mac_done
            mac_v_bools = [v.item() for v in mac_v]
            self._advance_subtask(idx, mac_v_bools)

            # After advancing, update last_obses to reflect new subtask hints
            if self.subtask_planner is not None and any(mac_v_bools):
                n_st = self.controller.n_subtask_dims
                base_obs = [o[:, :-n_st] for o in self.last_obses[idx]]
                self.last_obses[idx] = self._augment_obs(base_obs, idx)
                # Update last obs_history entry for agents whose subtask changed
                for aidx in range(self.n_agent):
                    if mac_v_bools[aidx] and self.obs_history[idx][aidx]:
                        old = self.obs_history[idx][aidx][-1]
                        base = old[:, :-n_st]
                        hint = self._get_subtask_hints(idx, aidx)
                        self.obs_history[idx][aidx][-1] = torch.cat(
                            [base, hint], dim=-1)

            # Episode done?
            terminate = env_return[-4]  # terminate tensor
            if terminate[0].item() or self.step_count[idx] == self.max_epi_step:
                self.n_epi_count += 1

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
                    for ai in range(self.n_agent):
                        self.train_len_macro_actions_new[ai].append(
                            self.macro_step_count[idx][ai])
                else:
                    self.eval_returns.append(info['r'])
                    self.eval_disc_returns.append(info['R'])
                    self.eval_epi_len.append(info['l'])
                    self.eval_returns_new.append(info['r'])
                    self.eval_disc_returns_new.append(info['R'])
                    self.eval_epi_len_new.append(info['l'])
                    self.eval_n_delivery_new.append(info['n_delivery'])
                    for ai in range(self.n_agent):
                        self.eval_len_macro_actions_new[ai].append(
                            self.macro_step_count[idx][ai])

                # Inline reset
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

                # New episode: generate plan and augment obs
                self._init_plan(idx)
                self.last_obses[idx] = self._augment_obs(
                    self.last_obses[idx], idx)

                self.last_valids[idx] = self.mac_done_to_tensor(
                    self.last_valids[idx])
                self.avail_actions[idx] = self.avail_action_to_tensor(
                    self.avail_actions[idx])
                self.episodes[idx] = []
                self.step_count[idx] = 0
                self.macro_step_count[idx] = [0] * self.n_agent

                self.obs_history[idx] = [[] for _ in range(self.n_agent)]
                self.time_seq[idx] = [[] for _ in range(self.n_agent)]
                self._construct_obs_history(self.last_obses[idx],
                                            self.last_valids[idx], idx)

    # ------------------------------------------------------------------ #
    #  _exp_to_tensor override                                            #
    # ------------------------------------------------------------------ #

    def _exp_to_tensor(self, env_idx, exp, eps):
        """Convert raw experience to 12-field tensor with augmented obs."""
        # Get base 12-field from parent
        base = super()._exp_to_tensor(env_idx, exp, eps)
        # base[0] = last_obs (List[tensor(1, 32)]), base[6] = next_obs

        if self.subtask_planner is None:
            return base

        last_obs = base[0]
        next_obs = base[6]

        # Augment obs with subtask hints
        last_obs_aug = self._augment_obs(last_obs, env_idx)
        next_obs_aug = self._augment_obs(next_obs, env_idx)

        return (last_obs_aug,   # 0
                base[1],        # 1: mac_start
                base[2],        # 2: avail_act
                base[3],        # 3: action
                base[4],        # 4: reward
                base[5],        # 5: j_r
                next_obs_aug,   # 6: next_obs
                base[7],        # 7: next_avail_act
                base[8],        # 8: terminate
                base[9],        # 9: mac_v
                base[10],       # 10: j_mac_v
                base[11])       # 11: exp_v
