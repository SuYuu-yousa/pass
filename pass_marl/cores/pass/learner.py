"""
PASSLearner: Extended learner for PASS framework.

Inherits from ACAC's Learner_ACAC. Key extensions:
- _get_input_shape: adds n_goal_types to obs dimensions for joint critic
- _sep_joint_exps: unpacks 15-field transitions, adds goal_ids to cen/dec exps
- _squeeze_cen_exp: generates goal_switch_mask for pseudo-termination
- _squeeze_dec_exp: extracts per-agent goal_ids for VS Monitor
- _get_gae: truncates GAE propagation at goal switch points
- train: unpacks extended cen_batch (12 fields), passes goal_switch_mask to _get_gae,
         integrates VS Monitor recording
"""

import copy
from itertools import chain
import numpy as np
import torch
from torch.optim import Adam
from torch.nn.utils import clip_grad_value_, clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence

from acac.acac_marl.cores.acac.learner_acac import Learner_ACAC


class PASSLearner(Learner_ACAC):
    """Extended learner with pseudo-termination GAE and VS Monitor integration."""

    def __init__(self, *args, n_goal_types=0, vs_monitor=None, **kwargs):
        self.n_goal_types = n_goal_types
        self.vs_monitor = vs_monitor
        # n_goal_types must be set BEFORE super().__init__ because
        # super().__init__ calls _create_joint_critic → _get_input_shape
        super().__init__(*args, **kwargs)

    def _get_input_shape(self):
        """Override to add goal dimensions to critic input shape."""
        base = super()._get_input_shape()
        if self.n_goal_types > 0:
            return [d + self.n_goal_types for d in base]
        return base

    def _sep_joint_exps(self, joint_exps):
        """
        Unpack 15-field transitions (original 12 + goal_ids + j_r_orig + j_r_llm).

        cen_exps: original 9 fields + goal_ids_cat (10 fields total)
        dec_exps: original 10 fields + goal_id per agent (11 fields total)
        """
        cen_exps = []
        dec_exps = [[] for _ in range(self.n_agent)]

        for (o, a_st, _avail_a, a, r, j_r, n_o, _n_avail_a, t,
             mac_v, j_mac_v, exp_v, goal_ids, j_r_orig, j_r_llm) in chain(*joint_exps):

            # goal_ids: List[tensor(1,1)] per agent
            # Concatenate to tensor(1, n_agent) for cen_exps
            goal_ids_cat = torch.cat([g.view(1) for g in goal_ids]).view(1, -1)  # (1, n_agent)

            cen_exps.append([
                torch.cat(o, dim=1).view(1, -1),       # joint obs
                torch.cat(a_st, dim=1).view(1, -1),     # action_start_all
                max(a_st),                               # joint_action_start
                j_r,                                     # joint reward (fused)
                torch.cat(n_o, dim=1).view(1, -1),      # next joint obs
                t,                                       # terminate
                torch.cat(mac_v).view(1, -1),            # mac_valid
                j_mac_v,                                 # joint_mac_valid
                exp_v[0],                                # exp_valid
                goal_ids_cat,                            # NEW: goal_ids (1, n_agent)
            ])

            for i in range(self.n_agent):
                dec_exps[i].append([
                    o[i],           # obs
                    a_st[i],        # action_start
                    max(a_st),      # joint_action_start
                    a[i],           # action
                    r[i],           # reward
                    n_o[i],         # next_obs
                    t,              # terminate
                    mac_v[i],       # mac_valid
                    j_mac_v,        # joint_mac_valid
                    exp_v[i],       # exp_valid
                    goal_ids[i],    # NEW: goal_id tensor(1,1)
                ])

        return cen_exps, dec_exps

    def _squeeze_cen_exp(self, cen_batch, batch_size, trace_len):
        """
        Override: squeeze centralized experience, generate goal_switch_mask.

        cen_batch has 10 fields (original 9 + goal_ids_cat).
        Returns squ_cen_batch with 12 elements (original 11 + goal_switch_mask).
        """
        # Unpack 10 fields
        (jobs_b, action_start_b, jaction_start_b, reward_b, next_jobs_b,
         terminate_b, mac_valid_b, j_mac_valid_b, exp_valid_b,
         goal_ids_b) = zip(*cen_batch)

        assert len(jobs_b) == trace_len * batch_size

        jo_b = torch.cat(jobs_b).view(batch_size, trace_len, -1).to(self.device)
        a_st_b = torch.cat(action_start_b).view(batch_size, trace_len, -1).to(self.device)
        ja_st_b = torch.cat(jaction_start_b).view(batch_size, trace_len).to(self.device)
        r_b = torch.cat(reward_b).view(batch_size, trace_len, -1).to(self.device)
        n_jo_b = torch.cat(next_jobs_b).view(batch_size, trace_len, -1).to(self.device)
        t_b = torch.cat(terminate_b).view(batch_size, trace_len, -1).to(self.device)
        mac_v_b = torch.cat(mac_valid_b).view(batch_size, trace_len, -1).to(self.device)
        j_mac_v_b = torch.cat(j_mac_valid_b).view(batch_size, trace_len).to(self.device)
        exp_v_b = torch.cat(exp_valid_b).view(batch_size, trace_len, -1).to(self.device)
        discount_b = torch.pow(
            torch.ones(jo_b.shape[0], 1) * self.gamma,
            torch.arange(jo_b.shape[1])
        ).unsqueeze(-1).to(self.device)

        # Goal IDs: (batch_size, trace_len, n_agent)
        gid_b = torch.cat(goal_ids_b).view(batch_size, trace_len, self.n_agent).to(self.device)

        if not (ja_st_b.sum(1) == j_mac_v_b.sum(1)).all():
            self._mac_start_filter(ja_st_b, j_mac_v_b)
        assert all(ja_st_b.sum(1) == j_mac_v_b.sum(1))

        squ_epi_len = j_mac_v_b.sum(1)
        squ_jo_b = self._squeeze_tensor_by_mac_valid(jo_b, j_mac_v_b)
        squ_r_b = self._squeeze_tensor_by_mac_valid(r_b, j_mac_v_b)
        squ_n_jo_b = self._squeeze_tensor_by_mac_valid(n_jo_b, j_mac_v_b)
        squ_t_b = self._squeeze_tensor_by_mac_valid(t_b, j_mac_v_b, padding_value=1.0)
        squ_mac_st_b = self._squeeze_tensor_by_mac_valid(a_st_b, ja_st_b)
        squ_mac_v_b = self._squeeze_tensor_by_mac_valid(mac_v_b, j_mac_v_b)
        squ_j_mac_v_b = self._squeeze_tensor_by_mac_valid(j_mac_v_b, j_mac_v_b)
        squ_exp_v_b = self._squeeze_tensor_by_mac_valid(exp_v_b, j_mac_v_b)
        squ_discount_b = self._squeeze_tensor_by_mac_valid(discount_b, j_mac_v_b)

        if self.controller.time_emb:
            jo_seq = torch.stack([torch.arange(1, jo_b.shape[1]+1)
                                  for _ in range(jo_b.shape[0])], dim=0).to(self.device)
            n_jo_seq = torch.stack([torch.arange(2, jo_b.shape[1]+2)
                                    for _ in range(jo_b.shape[0])], dim=0).to(self.device)
            squ_jo_seq = self._squeeze_tensor_by_mac_valid(jo_seq, ja_st_b)
            squ_n_jo_seq = self._squeeze_tensor_by_mac_valid(n_jo_seq, j_mac_v_b)
        else:
            squ_jo_seq = squ_n_jo_seq = None

        # PASS: squeeze goal_ids and generate goal_switch_mask
        squ_gid_b = self._squeeze_tensor_by_mac_valid(gid_b, j_mac_v_b)
        # squ_gid_b shape: (batch_size, max_squ_epi_len, n_agent)

        # goal_switch_mask: True where any agent's goal changed from previous step
        goal_switch_mask = torch.zeros(
            squ_gid_b.shape[0], squ_gid_b.shape[1], dtype=torch.bool
        ).to(self.device)
        if squ_gid_b.shape[1] > 1:
            changed = (squ_gid_b[:, 1:] != squ_gid_b[:, :-1]).any(dim=-1)
            goal_switch_mask[:, 1:] = changed

        squ_cen_batch = (squ_jo_b,
                         squ_r_b,
                         squ_n_jo_b,
                         squ_t_b,
                         squ_mac_v_b,
                         squ_j_mac_v_b,
                         squ_discount_b,
                         squ_exp_v_b,
                         squ_mac_st_b,
                         squ_jo_seq,
                         squ_n_jo_seq,
                         goal_switch_mask,  # NEW: 12th element
                         )
        return squ_cen_batch, squ_jo_b.shape[1], squ_epi_len

    def _squeeze_dec_exp(self, dec_batches, batch_size, trace_len, j_padded_mac_v_b):
        """
        Override: squeeze decentralized experience, extract per-agent goal_ids.

        dec_exps[i] has 11 fields (original 10 + goal_id).
        Returns squ_dec_batches with 8-element tuples (original 7 + squ_goal_id).
        """
        squ_dec_batches = []
        squ_epi_lens = []
        squ_trace_lens = []

        j_padded_mac_v_b = j_padded_mac_v_b.to(self.device)

        for idx, batch in enumerate(dec_batches):
            # Unpack 11 fields
            (obs_b, action_start_b, jaction_start_b, action_b, reward_b,
             next_obs_b, terminate_b, mac_valid_b, j_mac_valid_b,
             exp_valid_b, goal_id_b) = zip(*batch)

            assert len(obs_b) == trace_len * batch_size

            o_b = torch.cat(obs_b).view(batch_size, trace_len, -1).to(self.device)
            a_b = torch.cat(action_b).view(batch_size, trace_len, -1).to(self.device)
            a_st_b = torch.cat(action_start_b).view(batch_size, trace_len).to(self.device)
            ja_st_b = torch.cat(jaction_start_b).view(batch_size, trace_len).to(self.device)
            mac_v_b = torch.cat(mac_valid_b).view(batch_size, trace_len).to(self.device)
            j_mac_v_b = torch.cat(j_mac_valid_b).view(batch_size, trace_len).to(self.device)
            exp_v_b = torch.cat(exp_valid_b).view(batch_size, trace_len, -1).to(self.device)
            discount_b = torch.pow(
                torch.ones(o_b.shape[0], 1) * self.gamma,
                torch.arange(o_b.shape[1])
            ).unsqueeze(-1).to(self.device)

            # Goal IDs per agent: (batch_size, trace_len, 1)
            gid_b = torch.cat(goal_id_b).view(batch_size, trace_len, -1).to(self.device)

            if not (ja_st_b.sum(1) == j_mac_v_b.sum(1)).all():
                self._mac_start_filter(ja_st_b, j_mac_v_b)
            assert all(ja_st_b.sum(1) == j_mac_v_b.sum(1))

            if not (a_st_b.sum(1) == mac_v_b.sum(1)).all():
                self._mac_start_filter(a_st_b, mac_v_b)
            assert all(a_st_b.sum(1) == mac_v_b.sum(1))

            squ_epi_len = mac_v_b.sum(1)
            assert all(squ_epi_len == j_padded_mac_v_b[:, :, idx].sum(1))

            squ_o_b = self._squeeze_tensor_by_mac_valid(o_b, mac_v_b)
            squ_a_b = self._squeeze_tensor_by_mac_valid(a_b, mac_v_b)
            squ_discount_b = self._squeeze_tensor_by_mac_valid(discount_b, mac_v_b)
            squ_exp_v_b = self._squeeze_tensor_by_mac_valid(exp_v_b, mac_v_b)
            squ_gid_b = self._squeeze_tensor_by_mac_valid(gid_b, mac_v_b)

            squ_o_b_attn_mask = self._generate_masking(squ_epi_len).to(self.device)

            if self.controller.time_emb:
                o_seq = torch.stack([torch.arange(1, o_b.shape[1]+1)
                                     for _ in range(o_b.shape[0])], dim=0).to(self.device)
                squ_o_seq = torch.split_with_sizes(o_seq[a_st_b], list(squ_epi_len))
                squ_o_seq = pad_sequence(squ_o_seq, padding_value=torch.tensor(0.0),
                                         batch_first=True).to(self.device)
            else:
                squ_o_seq = None

            squ_j_epi_len = j_mac_v_b.sum(1)
            squ_mac_st_jb = torch.split_with_sizes(a_st_b[ja_st_b], list(squ_j_epi_len))
            squ_mac_st_jb = pad_sequence(squ_mac_st_jb, padding_value=torch.tensor(0.0),
                                          batch_first=True).to(self.device)

            squ_dec_batches.append((squ_o_b,
                                    squ_a_b,
                                    squ_discount_b,
                                    squ_exp_v_b,
                                    squ_o_b_attn_mask,
                                    squ_o_seq,
                                    squ_mac_st_jb,
                                    squ_gid_b,  # NEW: 8th element
                                    ))

            squ_epi_lens.append(squ_epi_len)
            squ_trace_lens.append(squ_o_b.shape[1])

        return squ_dec_batches, squ_trace_lens, squ_epi_lens

    def _get_gae(self, reward, initial_value, bootstrap, discount,
                 terminate, epi_len, goal_switch_mask=None):
        """
        Extended Macro-GAE with pseudo-termination at goal switch points.

        When goal_switch_mask[epi_idx][idx] == True, GAE propagation is truncated:
        advantage[epi_idx][idx] = delta (no carry from idx+1).

        Delta calculation is unchanged — bootstrap already contains V(s, g_new)
        because goal one-hot is embedded in obs.
        """
        mac_discount = discount / torch.cat(
            (self.gamma**-1 * torch.ones((discount.shape[0], 1, 1)).to(self.device),
             discount[:, 0:-1, :]),
            axis=1)

        mask = mac_discount.isnan()
        mac_discount[mask] = 0.0
        advantage = torch.zeros_like(reward).to(self.device)
        Gt = torch.zeros_like(reward).to(self.device)
        Gt_valid = torch.zeros_like(reward).to(torch.bool).to(self.device)

        for epi_idx, epi_r in enumerate(reward):
            end_step_idx = epi_len[epi_idx] - 1

            # Last step
            if not terminate[epi_idx][end_step_idx]:
                advantage[epi_idx][end_step_idx] = (
                    epi_r[end_step_idx]
                    + mac_discount[epi_idx][end_step_idx] * bootstrap[epi_idx][end_step_idx]
                    - bootstrap[epi_idx][end_step_idx - 1]
                )
            else:
                advantage[epi_idx][end_step_idx] = (
                    epi_r[end_step_idx] - bootstrap[epi_idx][end_step_idx - 1]
                )

            # Backward pass
            for idx in range(end_step_idx - 1, -1, -1):
                if idx == 0:
                    delta = (epi_r[idx]
                             + mac_discount[epi_idx][idx] * bootstrap[epi_idx][idx]
                             - initial_value[epi_idx])
                else:
                    delta = (epi_r[idx]
                             + mac_discount[epi_idx][idx] * bootstrap[epi_idx][idx]
                             - bootstrap[epi_idx][idx - 1])

                # PASS: truncate GAE at goal switch points
                if (goal_switch_mask is not None
                        and idx + 1 <= end_step_idx
                        and goal_switch_mask[epi_idx][idx + 1]):
                    # Next step is a goal switch → don't propagate from it
                    advantage[epi_idx][idx] = delta
                else:
                    advantage[epi_idx][idx] = (
                        delta
                        + mac_discount[epi_idx][idx] * self.GAE_lambda
                        * advantage[epi_idx][idx + 1]
                    )

            value = torch.zeros_like(reward[epi_idx])
            value[:end_step_idx] = torch.cat(
                [initial_value[epi_idx], bootstrap[epi_idx][:end_step_idx - 1]], dim=0)
            Gt[epi_idx] = advantage[epi_idx] + value
            Gt_valid[epi_idx][:epi_len[epi_idx]] = True

        if self.controller.use_popart:
            Gt_ = Gt[Gt_valid].unsqueeze(1)
            self.joint_critic_net.value.update(Gt_)
            Gt_ = self.joint_critic_net.value.normalize(Gt_)
            Gt_ = torch.split_with_sizes(Gt_, list(epi_len))
            Gt = pad_sequence(Gt_, padding_value=torch.tensor(0.0),
                              batch_first=True).to(self.device)
        return advantage, Gt

    def train(self, eps, c_hys_value, adv_hys_value, etrpy_w,
              critic_hys=False, adv_hys=False):
        """
        Override train to:
        1. Unpack 12-element cen_batch (original 11 + goal_switch_mask)
        2. Pass goal_switch_mask to _get_gae
        3. Unpack 8-element dec_batch (original 7 + squ_goal_id)
        4. Record VS Monitor data
        """
        batch, trace_len, epi_len = self.memory.sample()
        batch_size = len(batch)

        # Prepare cen and dec batches
        cen_batch, dec_batches = self._sep_joint_exps(batch)
        cen_batch, cen_trace_len, cen_epi_len = self._squeeze_cen_exp(
            cen_batch, batch_size, trace_len)

        # Unpack 12-element cen_batch (11 original + goal_switch_mask)
        (jobs, jr, n_jobs, j_terminate, mac_v_b, j_mac_v_b, j_discount,
         exp_valid, mac_st, jobs_seq, n_jobs_seq, goal_switch_mask) = cen_batch

        dec_batches, dec_trace_lens, dec_epi_lens = self._squeeze_dec_exp(
            dec_batches, batch_size, trace_len, mac_v_b)

        # Prepare training
        with torch.no_grad():
            old_init_value, old_bootstrap = self._get_bootstrap(
                jobs, n_jobs, j_mac_v_b, mac_v_b, n_jobs_seq)
            # PASS: pass goal_switch_mask to _get_gae
            adv_value, Gt = self._get_gae(
                jr, old_init_value, old_bootstrap, j_discount,
                j_terminate, cen_epi_len, goal_switch_mask=goal_switch_mask)

            # Compute log_old_pi(a|s) for each agent
            old_log_pi_a_agent = []
            for agent, d_batch, d_trace_len, d_epi_len in zip(
                    self.controller.agents, dec_batches,
                    dec_trace_lens, dec_epi_lens):
                # Unpack 8-element dec_batch
                (obs_agent, action_agent, discount_agent, exp_valid_agent,
                 obs_mask_agent, obs_seq_agent, mac_st_j,
                 squ_goal_id_agent) = d_batch

                if obs_agent.shape[1] == 0:
                    continue
                if not self.controller.time_emb:
                    obs_seq_agent = None

                action_logits_agent = agent.actor_net(
                    obs_agent, eps=eps, time_emb=obs_seq_agent)[0]
                old_log_pi_a_agent.append(
                    action_logits_agent.gather(-1, action_agent))

        # Repeat training
        for _ in range(self.n_train_repeat):
            actor_critic_loss = 0

            # Train joint critic
            values = self.joint_critic_net(jobs, mac_st, time_emb=jobs_seq)[0]
            V_value = torch.split_with_sizes(
                values[torch.amax(mac_st, dim=-1).to(torch.bool)],
                list(cen_epi_len))
            V_value = pad_sequence(
                V_value, padding_value=torch.tensor(0.0),
                batch_first=True).to(self.device)
            TD = Gt - V_value

            if critic_hys:
                TD = torch.max(TD * c_hys_value, TD)
            joint_critic_loss = torch.sum(exp_valid * TD * TD) / exp_valid.sum()
            actor_critic_loss += self.vf_coef * joint_critic_loss

            self.diagnostics[f'Joint/CriticLoss'].append(
                joint_critic_loss.detach().cpu().numpy())
            self.diagnostics[f'Joint/Value'].append(
                (torch.sum(exp_valid * V_value) / exp_valid.sum()).detach().cpu().numpy())
            self.diagnostics[f'Joint/Advantage'].append(
                (torch.sum(exp_valid * TD) / exp_valid.sum()).detach().cpu().numpy())
            self.diagnostics[f'Joint/VfCoef'].append(self.vf_coef)

            if not self.controller.share_encoder:
                self.joint_critic_optimizer.zero_grad()
                joint_critic_loss.backward()
                if self.grad_clip_value:
                    clip_grad_value_(self.joint_critic_net.parameters(),
                                     self.grad_clip_value)
                if self.grad_clip_norm:
                    clip_grad_norm_(self.joint_critic_net.parameters(),
                                    self.grad_clip_norm)
                self.joint_critic_optimizer.step()

            # Train actors
            for agent, d_batch, d_trace_len, epi_len_agent, old_log_pi_a in zip(
                    self.controller.agents, dec_batches,
                    dec_trace_lens, dec_epi_lens, old_log_pi_a_agent):

                # Unpack 8-element dec_batch
                (obs_agent, action_agent, discount_agent, exp_valid_agent,
                 obs_mask_agent, obs_seq_agent, mac_st_j,
                 squ_goal_id_agent) = d_batch

                action_logits_agent = agent.actor_net(
                    obs_agent, eps=eps, time_emb=obs_seq_agent)[0]
                log_pi_a = action_logits_agent.gather(-1, action_agent)

                pi_entropy = torch.distributions.Categorical(
                    logits=action_logits_agent * exp_valid_agent).entropy()
                pi_entropy = pi_entropy.view(obs_agent.shape[0], d_trace_len, 1)

                is_ratio = torch.exp(
                    (log_pi_a - old_log_pi_a) * exp_valid_agent)
                clipped_rate = (
                    torch.sum(torch.logical_or(
                        is_ratio < 1 - self.clip_ratio,
                        is_ratio > 1 + self.clip_ratio).to(float))
                    / torch.sum(exp_valid_agent))

                adv_agent = self._squeeze_tensor_by_mac_valid(adv_value, mac_st_j)

                pg_loss1 = exp_valid_agent * adv_agent * is_ratio
                pg_loss2 = exp_valid_agent * adv_agent * torch.clamp(
                    is_ratio, min=1 - self.clip_ratio, max=1 + self.clip_ratio)
                agent.actor_loss = (
                    (-torch.sum(torch.min(pg_loss1, pg_loss2), dim=-1, keepdim=True)
                     * exp_valid_agent).sum() / exp_valid_agent.sum())
                actor_critic_loss += agent.actor_loss

                self.diagnostics[f'Agent{agent.idx}/ActorLoss'].append(
                    agent.actor_loss.detach().cpu().numpy())
                self.diagnostics[f'Agent{agent.idx}/Entropy'].append(
                    (torch.sum(exp_valid_agent * pi_entropy)
                     / exp_valid_agent.sum()).detach().cpu().numpy())
                self.diagnostics[f'Agent{agent.idx}/ISRatio'].append(
                    (torch.sum(is_ratio * exp_valid_agent)
                     / torch.sum(exp_valid_agent)).detach().cpu().numpy())
                self.diagnostics[f'Agent{agent.idx}/ClipRate'].append(
                    clipped_rate.detach().cpu().numpy())

                # PASS: record VS Monitor data
                if self.vs_monitor is not None:
                    self.vs_monitor.record_batch(
                        agent.idx, squ_goal_id_agent, adv_agent)

                if not self.controller.share_encoder:
                    agent.actor_optimizer.zero_grad()
                    agent.actor_loss.backward()
                    if self.grad_clip_value:
                        clip_grad_value_(agent.actor_net.parameters(),
                                         self.grad_clip_value)
                    if self.grad_clip_norm:
                        clip_grad_norm_(agent.actor_net.parameters(),
                                        self.grad_clip_norm)
                    agent.actor_optimizer.step()

            if self.controller.share_encoder:
                self.actor_critic_optimizer.zero_grad()
                actor_critic_loss.backward()
                if self.grad_clip_value:
                    clip_grad_value_(self.actor_critic_parameters,
                                     self.grad_clip_value)
                if self.grad_clip_norm:
                    clip_grad_norm_(self.actor_critic_parameters,
                                    self.grad_clip_norm)
                self.actor_critic_optimizer.step()
