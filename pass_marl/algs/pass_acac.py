"""
PASS_ACAC v3: Subtask-hint augmented ACAC.

Simplified from v2:
- No GoalSpace, no SMC, no VSMonitor, no LLMClient
- No reward shaping, no lambda_llm, no pseudo-termination GAE
- SubtaskPlanner generates subtask sequences, hints encoded in obs
- Standard 12-field transitions, standard GAE
"""

import time
import os
import numpy as np

from acac.acac_marl.algs.acac import AgentCentricActorCritic
from acac.acac_marl.cores.acac.utils import (
    Linear_Decay, save_train_data, save_test_data, save_policies
)
from acac.acac_marl.misc.wandb_utils import log_stat_wandb
from acac.acac_marl.misc.logger import logger

import importlib as _il
_pass_memory = _il.import_module("pass_marl.cores.pass.memory")
_pass_controller = _il.import_module("pass_marl.cores.pass.controller")
_pass_learner = _il.import_module("pass_marl.cores.pass.learner")
_pass_runner = _il.import_module("pass_marl.cores.pass.envs_runner")

PASSMemory = _pass_memory.PASSMemory
PASSMAC = _pass_controller.PASSMAC
PASSLearner = _pass_learner.PASSLearner
PASSEnvsRunner = _pass_runner.PASSEnvsRunner

from pass_marl.smc.subtask_planner import SubtaskPlanner


class PASS_ACAC(AgentCentricActorCritic):
    """PASS v3: ACAC + SubtaskPlanner subtask hints in obs."""

    def __init__(self, env, **kwargs):
        # ---- 1. Extract PASS-specific params ----
        self.subtask_enabled = kwargs.pop('subtask_enabled', True)
        task_name = kwargs.pop('task_name', '')

        # Pop legacy v2 params so they don't reach parent __init__
        for _k in ('smc_enabled', 'n_goal_types', 'goal_config', 'goal_source',
                    'smc_max_iterations', 'smc_v_threshold', 'smc_warmup_episodes',
                    'smc_warmup_critic_loss_threshold', 'smc_trigger_mode',
                    'smc_periodic_steps', 'smc_strategy', 'lambda_llm_init',
                    'lambda_llm_min', 'lambda_llm_decay_steps',
                    'vs_replan_threshold', 'llm_api_base', 'llm_model_name',
                    'llm_api_key', 'llm_temperature', 'n_action'):
            kwargs.pop(_k, None)

        # Store params needed for rebuilding components
        self._obs_last_action = kwargs.get('obs_last_action', False)
        self._gamma = kwargs.get('gamma', 0.99)
        self._seed = kwargs.get('seed', 0)
        self._train_freq = kwargs.get('train_freq', 8)
        self._trace_len = kwargs.get('trace_len', 200)
        self._parallel = kwargs.get('parallel', True)
        self._env_terminate_step = kwargs.get('env_terminate_step', 200)
        self._n_env = kwargs.get('n_env', 1)

        # ---- Enforce share_encoder constraints ----
        if kwargs.get('share_encoder', False):
            a_mlp = kwargs.get('a_mlp_layer_size', [64, 64])
            c_mlp = kwargs.get('c_mlp_layer_size', [128, 64])
            if a_mlp[0] != c_mlp[0]:
                a_mlp[0] = c_mlp[0]
                kwargs['a_mlp_layer_size'] = a_mlp
            if kwargs.get('a_rnn_layer_size', 64) != kwargs.get('c_rnn_layer_size', 64):
                kwargs['a_rnn_layer_size'] = kwargs.get('c_rnn_layer_size', 64)
            if kwargs.get('time_emb', False) and not kwargs.get('time_emb_actor', False):
                kwargs['time_emb_actor'] = True
        if kwargs.get('time_emb_actor', False):
            kwargs['time_emb'] = True

        # ---- 2. Call parent __init__ (creates 32-dim components) ----
        super().__init__(env, **kwargs)

        # ---- 3. Initialize SubtaskPlanner ----
        if not task_name:
            task_name = (getattr(env, 'task', None) or
                         getattr(getattr(env, 'env', None), 'task', ''))
            if isinstance(task_name, int):
                # task is an int index, try to get the task name string
                task_name = str(task_name)

        self.subtask_planner = None
        # n_subtask_dims = n_agent (one hint per agent) + 1 (progress)
        self.n_subtask_dims = env.n_agent + 1 if self.subtask_enabled else 0

        if self.subtask_enabled:
            self.subtask_planner = SubtaskPlanner(
                task_name=task_name,
                n_action=env.n_action[0],
            )

        # ---- 4. Replace components with augmented obs dims ----
        if self.n_subtask_dims > 0:
            obs_size_aug = [d + self.n_subtask_dims for d in env.obs_size]

            # 4a. Memory
            self.memory = PASSMemory(
                obs_size_aug, env.n_action,
                self._obs_last_action,
                size=self._train_freq,
            )

            # 4b. Controller
            self.controller = PASSMAC(
                env, self._obs_last_action,
                n_subtask_dims=self.n_subtask_dims,
                a_mlp_layer_size=self.controller.a_mlp_layer_size,
                a_rnn_layer_size=self.controller.a_rnn_layer_size,
                c_mlp_layer_size=self.controller.c_mlp_layer_size,
                c_rnn_layer_size=self.controller.c_rnn_layer_size,
                device=self.controller.device,
                time_emb=self.time_emb,
                time_emb_actor=self.time_emb_actor,
                init_critic=False,
                share_encoder=self.share_encoder,
                use_attention=self.use_attention,
                cc_n_head=self.cc_n_head,
                enc_n_head=self.enc_n_head,
                n_layer=self.n_layer,
                value_head=self.value_head,
                time_emb_alg=self.time_emb_alg,
                time_emb_dim=self.time_emb_dim,
                max_timestep=self._env_terminate_step,
                use_actor_ln=self.use_actor_ln,
                duplicate=self.duplicate,
            )

            # 4c. Learner
            self.learner = PASSLearner(
                env, self.controller, self.memory, self._gamma,
                self._obs_last_action,
                n_subtask_dims=self.n_subtask_dims,
                a_lr=self.learner.a_lr,
                c_lr=self.learner.c_lr,
                c_mlp_layer_size=self.learner.c_mlp_layer_size,
                c_rnn_layer_size=self.learner.c_rnn_layer_size,
                c_train_iteration=self.learner.c_train_iteration,
                c_target_update_freq=self.learner.c_target_update_freq,
                n_train_repeat=self.learner.n_train_repeat,
                n_minibatch=self.learner.n_minibatch,
                tau=self.learner.tau,
                grad_clip_value=self.learner.grad_clip_value,
                grad_clip_norm=self.learner.grad_clip_norm,
                n_step_TD=self.learner.n_step_TD,
                TD_lambda=self.learner.TD_lambda,
                GAE_lambda=self.learner.GAE_lambda,
                device=self.learner.device,
                clip_ratio=self.learner.clip_ratio,
                vf_coef=self.learner.vf_coef,
            )

            # 4d. EnvsRunner
            self.envs_runner.close()
            self.envs_runner = PASSEnvsRunner(
                env, self._n_env, self.controller, self.memory,
                self._env_terminate_step, self._gamma, self._seed,
                self._obs_last_action, self._trace_len, self._parallel,
                subtask_planner=self.subtask_planner,
            )

        # Override save/load
        self.save_fn = self._save_checkpoint
        self.load_fn = self._load_checkpoint

        print('PASS_ACAC v3 initialized ======================================================')
        print(f'  subtask_enabled={self.subtask_enabled}, '
              f'n_subtask_dims={self.n_subtask_dims}')

    def learn(self):
        """Training loop — same as base ACAC, no SMC integration needed."""
        epi_count = 0
        if self.resume:
            epi_count, self.eval_returns = self.load_fn(
                self.seed, self.save_dir, self.controller,
                self.learner, self.envs_runner)

        epoch_start_time = time.time()
        save_checkpoint_ind = 0
        timestep_gap = int(self.max_timesteps // self.max_checkpoint)

        while self.total_timesteps < self.max_timesteps:
            eps = self.eps_call.get_value(epi_count)
            c_hys_value = self.c_hys_call.get_value(epi_count)
            adv_hys_value = self.adv_hys_call.get_value(epi_count)
            etrpy_w = self.etrpy_w_call.get_value(epi_count)

            # Sampling
            sampling_start = time.time()
            self.envs_runner.run(eps=eps, n_epis=self.train_freq)
            self.sampling_time += time.time() - sampling_start

            # Training
            train_start = time.time()
            self.learner.train(
                eps, c_hys_value, adv_hys_value, etrpy_w,
                self.critic_hys, self.adv_hys)
            self.training_time += time.time() - train_start

            if not self.sample_epi:
                self.memory.buf.clear()

            epi_count += self.train_freq

            # Update target nets
            if self.c_target_soft_update:
                self.learner.update_critic_target_net(soft=True)
                self.learner.update_actor_target_net(soft=True)
            elif epi_count % self.c_target_update_freq == 0:
                self.learner.update_critic_target_net()
                self.learner.update_actor_target_net()

            # Evaluation
            if (self.eval_policy
                    and epi_count % (self.eval_freq
                                     - (self.eval_freq % self.train_freq)) == 0):
                self.envs_runner.run(n_epis=self.eval_num_epi, test_mode=True)
                assert len(self.envs_runner.eval_returns) >= self.eval_num_epi
                self.eval_returns.append(
                    np.mean(self.envs_runner.eval_returns[-self.eval_num_epi:]))
                self.envs_runner.eval_returns = []

                self.epoch_time = time.time() - epoch_start_time
                self.total_time += self.epoch_time

                logger.log(f'Episode {epi_count} | Eval Finished')
                self.log_diagnostics(epi_count, eps)

                if self.eval_returns[-1] == np.max(self.eval_returns):
                    save_policies(self.seed, self.controller.agents, self.save_dir)

                epoch_start_time = time.time()
                self.sampling_time = 0
                self.training_time = 0

            # Checkpoint
            if self.total_timesteps > (save_checkpoint_ind + 1) * timestep_gap:
                self.save_fn(
                    self.seed, epi_count, self.eval_returns,
                    self.controller, self.learner, self.envs_runner,
                    self.save_dir, max_save=self.max_checkpoint + 1)
                save_checkpoint_ind += 1

        # Final save
        self.save_fn(
            self.seed, epi_count, self.eval_returns,
            self.controller, self.learner, self.envs_runner,
            self.save_dir, max_save=self.max_checkpoint + 1)
        self.envs_runner.close()
        print(f"[{self.seed}] PASS v3 training complete.", flush=True)

    def log_diagnostics(self, epi_count, eps):
        """Diagnostics logging."""
        wandb_log_stats = {}

        runner_diag = self.envs_runner.get_diagnostics()
        for k, v in runner_diag.items():
            if 'Agent' in k:
                if 'NMacroActions' in k:
                    logger.record_tabular(k, np.mean(v))
                    wandb_log_stats[k] = np.mean(v)
            else:
                logger.record_tabular_misc_stat(k, v)

        wandb_log_stats['Train/Return'] = np.mean(runner_diag['Train/Return'])
        wandb_log_stats['Train/EpiLen'] = np.mean(runner_diag['Train/EpiLen'])
        wandb_log_stats['Eval/Return'] = np.mean(runner_diag['Eval/Return'])
        wandb_log_stats['Eval/EpiLen'] = np.mean(runner_diag['Eval/EpiLen'])
        for prefix in ["Train/", "Eval/"]:
            for k in ["NumDelivery", "PickRate"]:
                key = prefix + k
                if key in runner_diag:
                    wandb_log_stats[key] = np.mean(runner_diag[key])

        self.total_timesteps += np.sum(runner_diag['Train/EpiLen'])

        learner_diag = self.learner.get_diagnostics()
        for k, v in learner_diag.items():
            logger.record_tabular(k, np.mean(v))
            wandb_log_stats[k] = np.mean(v)

        logger.record_tabular('Eps', eps)
        logger.record_tabular('Episodes', epi_count)
        logger.record_tabular('Timesteps', self.total_timesteps)
        logger.record_tabular('SamplingTime', self.sampling_time)
        logger.record_tabular('TrainingTime', self.training_time)
        logger.record_tabular('EpochTime', self.epoch_time)
        logger.record_tabular('TotalTime', self.total_time)
        logger.dump_tabular(with_prefix=False, with_timestamp=False)

        wandb_log_stats['Timesteps'] = self.total_timesteps
        wandb_log_stats['Episodes'] = epi_count
        if self.wandb:
            log_stat_wandb(wandb_log_stats, step=self.total_timesteps)

    # ------------------------------------------------------------------ #
    #  Checkpoint save/load                                               #
    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, run_id, epi_count, eval_returns,
                         controller, learner, envs_runner,
                         save_dir, max_save=2):
        """Save checkpoint: ACAC state only (no SMC/VS state in v3)."""
        import torch as _torch
        import random as _random

        save_base = os.path.join('data', 'performance', save_dir, 'ckpt')
        os.makedirs(save_base, exist_ok=True)
        PATH = os.path.join(save_base, f'{run_id}_genric_' + '{}.tar')

        for n in range(max_save - 1, 0, -1):
            src = PATH.format(n)
            dst = PATH.format(n + 1)
            if os.path.isfile(src):
                os.replace(src, dst)
        PATH = PATH.format(1)

        save_dict = {
            'epi_count': epi_count,
            'random_state': _random.getstate(),
            'np_random_state': np.random.get_state(),
            'torch_random_state': _torch.random.get_rng_state(),
            'envs_runner_returns': envs_runner.train_returns,
            'eval_returns': eval_returns,
            'joint_critic_net_state_dict':
                learner.joint_critic_net.state_dict(),
            'joint_critic_tgt_net_state_dict':
                learner.joint_critic_tgt_net.state_dict(),
            'joint_critic_optimizer_state_dict': (
                learner.joint_critic_optimizer.state_dict()
                if learner.joint_critic_optimizer is not None else None),
            'actor_critic_optimizer_state_dict': (
                learner.actor_critic_optimizer.state_dict()
                if getattr(learner, 'actor_critic_optimizer', None)
                is not None else None),
        }

        _torch.save(save_dict, PATH)

        # Save env random states
        for idx, parent in enumerate(envs_runner.parents):
            parent.send(('get_rand_states', None))
        for idx, parent in enumerate(envs_runner.parents):
            env_path = os.path.join(
                save_base, f'{run_id}_env_rand_states_{idx}_' + '{}.tar')
            rand_states = parent.recv()
            for n in range(max_save - 1, 0, -1):
                src = env_path.format(n)
                dst = env_path.format(n + 1)
                if os.path.isfile(src):
                    os.replace(src, dst)
            _torch.save(rand_states, env_path.format(1))

        # Save agent models
        for idx, agent in enumerate(controller.agents):
            agent_path = os.path.join(
                save_base, f'{run_id}_agent_{idx}_' + '{}.tar')
            for n in range(max_save - 1, 0, -1):
                src = agent_path.format(n)
                dst = agent_path.format(n + 1)
                if os.path.isfile(src):
                    os.replace(src, dst)
            _torch.save({
                'actor_net_state_dict': agent.actor_net.state_dict(),
                'actor_optimizer_state_dict': (
                    agent.actor_optimizer.state_dict()
                    if agent.actor_optimizer is not None else None),
            }, agent_path.format(1))

        print(f"PASS v3 checkpoint saved: {PATH}")

    def _load_checkpoint(self, run_id, save_dir, controller, learner,
                         envs_runner):
        """Load checkpoint."""
        import torch as _torch
        import random as _random

        load_base = os.path.join('data', 'performance', save_dir, 'ckpt_saved')
        PATH = os.path.join(load_base, f'{run_id}_genric_1.tar')
        ckpt = _torch.load(PATH)

        epi_count = ckpt['epi_count']
        _random.setstate(ckpt['random_state'])
        np.random.set_state(ckpt['np_random_state'])
        _torch.set_rng_state(ckpt['torch_random_state'])
        envs_runner.train_returns = ckpt['envs_runner_returns']
        eval_returns = ckpt['eval_returns']
        learner.joint_critic_net.load_state_dict(
            ckpt['joint_critic_net_state_dict'])
        learner.joint_critic_tgt_net.load_state_dict(
            ckpt['joint_critic_tgt_net_state_dict'])
        if (learner.joint_critic_optimizer is not None
                and ckpt.get('joint_critic_optimizer_state_dict')):
            learner.joint_critic_optimizer.load_state_dict(
                ckpt['joint_critic_optimizer_state_dict'])

        # Load env random states
        for idx, parent in enumerate(envs_runner.parents):
            env_path = os.path.join(
                load_base, f'{run_id}_env_rand_states_{idx}_1.tar')
            rand_states = _torch.load(env_path)
            parent.send(('load_rand_states', rand_states))

        # Load agent models
        for idx, agent in enumerate(controller.agents):
            agent_path = os.path.join(
                load_base, f'{run_id}_agent_{idx}_1.tar')
            agent_ckpt = _torch.load(agent_path)
            agent.actor_net.load_state_dict(
                agent_ckpt['actor_net_state_dict'])
            if (agent.actor_optimizer is not None
                    and agent_ckpt.get('actor_optimizer_state_dict')):
                agent.actor_optimizer.load_state_dict(
                    agent_ckpt['actor_optimizer_state_dict'])

        print(f"PASS v3 checkpoint loaded: {PATH}")
        return epi_count, eval_returns
