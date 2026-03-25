"""
PASS_ACAC: Main algorithm class for PASS framework.

Inherits from ACAC's AgentCentricActorCritic. Key extensions:
- Initializes SMC modules (GoalSpace, LLMClient, StateTextualizer, SMC, VSMonitor)
- Replaces parent's 32-dim components with 42-dim PASS versions
- Integrates SMC lambda decay, warmup checking, and VS diagnostics into learn()

Critical initialization order:
1. Extract SMC params
2. super().__init__() — creates base 32-dim components
3. Initialize SMC modules
4. Replace components: Memory → Controller → Learner → EnvsRunner
5. Bind critic_net to SMC
"""

import time
import os
import json
import numpy as np

from acac.acac_marl.algs.acac import AgentCentricActorCritic
from acac.acac_marl.cores.acac.utils import Linear_Decay, save_train_data, save_test_data, save_policies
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

from pass_marl.goal.goal_space import GoalSpace
from pass_marl.smc.smc import SemanticMetaController
from pass_marl.smc.llm_client import LLMClient
from pass_marl.smc.state_text import StateTextualizer
from pass_marl.monitor.vs_monitor import ValueShieldingMonitor


class PASS_ACAC(AgentCentricActorCritic):
    """PASS framework main algorithm, extending ACAC with SMC integration."""

    def __init__(self, env, **kwargs):
        # ---- 1. Extract PASS-specific params before super().__init__ ----
        self.smc_enabled = kwargs.pop('smc_enabled', True)
        self.n_goal_types = kwargs.pop('n_goal_types', 10)
        goal_config = kwargs.pop('goal_config', None)
        goal_source = kwargs.pop('goal_source', 'smc')

        # Collect SMC/LLM/VS params
        smc_max_iterations = kwargs.pop('smc_max_iterations', 3)
        smc_v_threshold = kwargs.pop('smc_v_threshold', 0.0)
        smc_warmup_episodes = kwargs.pop('smc_warmup_episodes', 50)
        smc_warmup_critic_loss_threshold = kwargs.pop('smc_warmup_critic_loss_threshold', None)
        smc_trigger_mode = kwargs.pop('smc_trigger_mode', 'episode_start+periodic')
        smc_periodic_steps = kwargs.pop('smc_periodic_steps', 30)
        smc_strategy = kwargs.pop('smc_strategy', 'rule_based')
        lambda_llm_init = kwargs.pop('lambda_llm_init', 0.1)
        lambda_llm_min = kwargs.pop('lambda_llm_min', 0.02)
        lambda_llm_decay_steps = kwargs.pop('lambda_llm_decay_steps', 10000)
        vs_replan_threshold = kwargs.pop('vs_replan_threshold', 3)
        llm_api_base = kwargs.pop('llm_api_base', None)
        llm_model_name = kwargs.pop('llm_model_name', None)
        llm_api_key = kwargs.pop('llm_api_key', None)
        llm_temperature = kwargs.pop('llm_temperature', 0.7)

        # Store for later use
        self._goal_source = goal_source
        self._smc_trigger_mode = smc_trigger_mode
        self._smc_periodic_steps = smc_periodic_steps

        # ---- 2. Call parent __init__ (creates 32-dim components) ----
        # Store params we need to re-pass when rebuilding components
        self._obs_last_action = kwargs.get('obs_last_action', False)
        self._gamma = kwargs.get('gamma', 0.99)
        self._seed = kwargs.get('seed', 0)
        self._train_freq = kwargs.get('train_freq', 8)
        self._trace_len = kwargs.get('trace_len', 200)
        self._parallel = kwargs.get('parallel', True)
        self._env_terminate_step = kwargs.get('env_terminate_step', 200)
        self._n_env = kwargs.get('n_env', 1)

        # ---- Enforce share_encoder constraints (same as ACAC main) ----
        # When share_encoder=True, actor and critic share the same GRUEncoder.
        # The encoder's fc1 input dim is determined at creation time by
        # time_emb_actor. If critic uses time_emb, it concatenates time
        # embedding to the input before calling the shared encoder, so the
        # encoder must have been created with matching input dim.
        # Also, shared encoder requires matching mlp_layer_size[0] and
        # rnn_layer_size between actor and critic.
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

        super().__init__(env, **kwargs)

        # ---- 3. Initialize SMC modules ----
        if self.smc_enabled:
            self.goal_space = GoalSpace(config_path=goal_config)
            # Override n_goal_types from goal_space if not explicitly set
            if self.n_goal_types != self.goal_space.n_types:
                self.n_goal_types = self.goal_space.n_types

            llm_client = None
            state_textualizer = None
            _task_name = (getattr(env, 'task', None) or
                          getattr(getattr(env, 'env', None), 'task', ''))
            if smc_strategy in ('llm', 'mock_llm'):
                llm_client = LLMClient(
                    api_base=llm_api_base or 'https://api.openai.com/v1',
                    model_name=llm_model_name or 'gpt-4',
                    api_key=llm_api_key,
                    temperature=llm_temperature,
                    mock_mode=(smc_strategy == 'mock_llm'),
                    task_name=_task_name,
                )
                state_textualizer = StateTextualizer(
                    task_name=_task_name,
                    map_type=getattr(env, 'map_type', 'unknown'),
                    max_steps=self._env_terminate_step,
                )
            # For mock_llm, use "llm" strategy in SMC so it goes through
            # the full Agentic Loop (Perceive→Reason→Verify→Refine)
            _smc_strategy = 'llm' if smc_strategy == 'mock_llm' else smc_strategy

            self.smc = SemanticMetaController(
                goal_space=self.goal_space,
                llm_client=llm_client,
                state_textualizer=state_textualizer,
                critic_net=None,  # bound after PASSLearner creation
                n_goal_types=self.n_goal_types,
                max_iterations=smc_max_iterations,
                v_threshold=smc_v_threshold,
                warmup_episodes=smc_warmup_episodes,
                warmup_critic_loss_threshold=smc_warmup_critic_loss_threshold,
                lambda_llm_init=lambda_llm_init,
                lambda_llm_min=lambda_llm_min,
                lambda_llm_decay_steps=lambda_llm_decay_steps,
                strategy=_smc_strategy,
                trigger_on_episode_start='episode_start' in smc_trigger_mode,
                periodic_steps=smc_periodic_steps,
                task_name=_task_name,
            )
            self.vs_monitor = ValueShieldingMonitor(
                n_agent=env.n_agent,
                replan_threshold=vs_replan_threshold,
            )
        else:
            self.goal_space = None
            self.smc = None
            self.vs_monitor = None

        # ---- 4. Replace parent's 32-dim components with PASS 42-dim versions ----
        if self.n_goal_types > 0:
            obs_size_with_goal = [d + self.n_goal_types for d in env.obs_size]

            # 4a. Replace Memory
            self.memory = PASSMemory(
                obs_size_with_goal, env.n_action,
                self._obs_last_action,
                size=self._train_freq,
                n_goal_types=self.n_goal_types,
            )

            # 4b. Replace Controller (PASSMAC)
            self.controller = PASSMAC(
                env, self._obs_last_action,
                n_goal_types=self.n_goal_types,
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

            # 4c. Replace Learner (PASSLearner)
            self.learner = PASSLearner(
                env, self.controller, self.memory, self._gamma,
                self._obs_last_action,
                n_goal_types=self.n_goal_types,
                vs_monitor=self.vs_monitor,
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

            # 4d. Close old EnvsRunner's worker processes, then replace
            self.envs_runner.close()
            self.envs_runner = PASSEnvsRunner(
                env, self._n_env, self.controller, self.memory,
                self._env_terminate_step, self._gamma, self._seed,
                self._obs_last_action, self._trace_len, self._parallel,
                smc=self.smc,
                goal_space=self.goal_space,
                n_goal_types=self.n_goal_types,
                smc_trigger_mode=self._smc_trigger_mode,
                smc_periodic_steps=self._smc_periodic_steps,
                goal_source=self._goal_source,
            )

            # 4e. Bind critic_net to SMC (delayed binding)
            if self.smc is not None:
                self.smc.critic_net = self.learner.joint_critic_net

        # Override save/load functions for PASS
        self.save_fn = self._save_checkpoint
        self.load_fn = self._load_checkpoint

        print('PASS_ACAC initialized =========================================================')
        print(f'  smc_enabled={self.smc_enabled}, n_goal_types={self.n_goal_types}')
        print(f'  goal_source={self._goal_source}, strategy={smc_strategy}')

    def learn(self):
        """
        Training loop extending ACAC's learn() with SMC integration.

        After each learner.train():
        - Update lambda_llm decay
        - Check warmup status
        - Collect VS diagnostics
        - Check replan signals
        """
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

            # PASS: post-training SMC updates
            if self.smc is not None:
                # Update lambda_llm decay
                self.smc.update_lambda(self.total_timesteps)
                # Check warmup status using critic loss
                critic_loss = None
                if self.learner.diagnostics.get('Joint/CriticLoss'):
                    critic_loss = float(np.mean(
                        self.learner.diagnostics['Joint/CriticLoss']))
                self.smc.check_warmup(critic_loss)

            # Update target nets
            if self.c_target_soft_update:
                self.learner.update_critic_target_net(soft=True)
                self.learner.update_actor_target_net(soft=True)
            elif epi_count % self.c_target_update_freq == 0:
                self.learner.update_critic_target_net()
                self.learner.update_actor_target_net()

            # Evaluation
            if (self.eval_policy
                    and epi_count % (self.eval_freq - (self.eval_freq % self.train_freq)) == 0):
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

            # Checkpoint saving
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
        print(f"[{self.seed}] PASS training complete.", flush=True)

    def log_diagnostics(self, epi_count, eps):
        """Extended diagnostics with SMC and VS metrics."""
        wandb_log_stats = {}

        # Runner diagnostics (same as parent)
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

        # Learner diagnostics
        learner_diag = self.learner.get_diagnostics()
        for k, v in learner_diag.items():
            logger.record_tabular(k, np.mean(v))
            wandb_log_stats[k] = np.mean(v)

        # PASS: SMC diagnostics
        if self.smc is not None:
            smc_diag = self.smc.get_diagnostics()
            for k, v in smc_diag.items():
                logger.record_tabular(k, v)
                wandb_log_stats[k] = v

        # PASS: VS Monitor diagnostics
        if self.vs_monitor is not None:
            vs_diag = self.vs_monitor.get_diagnostics()
            for k, v in vs_diag.items():
                if isinstance(v, (int, float)):
                    logger.record_tabular(k, v)
                    wandb_log_stats[k] = v
                elif isinstance(v, dict):
                    for gid, gv in v.items():
                        key = f'{k}/goal_{gid}'
                        logger.record_tabular(key, gv)
                        wandb_log_stats[key] = gv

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
    #  Checkpoint save/load (Task 10.5)                                   #
    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, run_id, epi_count, eval_returns,
                         controller, learner, envs_runner,
                         save_dir, max_save=2):
        """Extended checkpoint: saves ACAC state + PASS-specific state."""
        import torch as _torch
        import random as _random

        save_base = os.path.join('data', 'performance', save_dir, 'ckpt')
        os.makedirs(save_base, exist_ok=True)
        PATH = os.path.join(save_base, f'{run_id}_genric_' + '{}.tar')

        # Rotate old checkpoints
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
            'joint_critic_net_state_dict': learner.joint_critic_net.state_dict(),
            'joint_critic_tgt_net_state_dict': learner.joint_critic_tgt_net.state_dict(),
            'joint_critic_optimizer_state_dict': (
                learner.joint_critic_optimizer.state_dict()
                if learner.joint_critic_optimizer is not None else None),
            'actor_critic_optimizer_state_dict': (
                learner.actor_critic_optimizer.state_dict()
                if getattr(learner, 'actor_critic_optimizer', None) is not None
                else None),
        }

        # PASS-specific state
        if self.smc is not None:
            save_dict['pass_smc'] = {
                'lambda_llm': self.smc.lambda_llm,
                'warmup_active': self.smc.warmup_active,
                'episode_count': self.smc.episode_count,
                'smc_call_count': self.smc.smc_call_count,
            }
        if self.vs_monitor is not None:
            save_dict['pass_vs'] = {
                'consecutive_suppressed': list(self.vs_monitor.consecutive_suppressed),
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

        print(f"PASS checkpoint saved: {PATH}")

    def _load_checkpoint(self, run_id, save_dir, controller, learner, envs_runner):
        """Extended checkpoint load: restores ACAC state + PASS-specific state."""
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
        learner.joint_critic_net.load_state_dict(ckpt['joint_critic_net_state_dict'])
        learner.joint_critic_tgt_net.load_state_dict(ckpt['joint_critic_tgt_net_state_dict'])
        if learner.joint_critic_optimizer is not None and ckpt.get('joint_critic_optimizer_state_dict'):
            learner.joint_critic_optimizer.load_state_dict(ckpt['joint_critic_optimizer_state_dict'])

        # Restore PASS-specific state
        if self.smc is not None and 'pass_smc' in ckpt:
            smc_state = ckpt['pass_smc']
            self.smc.lambda_llm = smc_state['lambda_llm']
            self.smc.warmup_active = smc_state['warmup_active']
            self.smc.episode_count = smc_state['episode_count']
            self.smc.smc_call_count = smc_state['smc_call_count']
        if self.vs_monitor is not None and 'pass_vs' in ckpt:
            vs_state = ckpt['pass_vs']
            self.vs_monitor.consecutive_suppressed = list(vs_state['consecutive_suppressed'])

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
            agent.actor_net.load_state_dict(agent_ckpt['actor_net_state_dict'])
            if agent.actor_optimizer is not None and agent_ckpt.get('actor_optimizer_state_dict'):
                agent.actor_optimizer.load_state_dict(agent_ckpt['actor_optimizer_state_dict'])

        print(f"PASS checkpoint loaded: {PATH}")
        return epi_count, eval_returns
