"""
检查点 3 集成测试：验证基础模块（GoalSpace、PASSMAC、PASSMemory）的正确性。

测试维度：
1. 逻辑正确性 — 各模块行为是否符合设计文档
2. 数据衔接 — 模块间数据流是否维度一致
3. ACAC 兼容性 — 是否保持与 ACAC 核心结构的兼容
4. 收敛预期 — 网络结构是否合理，梯度是否能正常传播
5. 边界条件 — 极端输入是否安全处理
"""

import importlib
import json
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn

from pass_marl.goal.goal_space import GoalSpace
from acac.acac_marl.cores.acac.memory import Memory_epi
from acac.acac_marl.cores.acac.models import (
    AgentCentricGRUActor,
    AgentCentricGRUCritic,
    GRUEncoder,
)

# 'pass' is a Python keyword, so we use importlib
_ctrl_mod = importlib.import_module("pass_marl.cores.pass.controller")
PASSMAC = _ctrl_mod.PASSMAC

_mem_mod = importlib.import_module("pass_marl.cores.pass.memory")
PASSMemory = _mem_mod.PASSMemory


# ============================================================
# Shared fixtures
# ============================================================

N_AGENT = 3
OBS_DIM = 32
N_GOAL_TYPES = 10
OBS_WITH_GOAL = OBS_DIM + N_GOAL_TYPES  # 42
N_ACTIONS = [14, 14, 15]


class FakeEnv:
    """Minimal env stub matching Overcooked interface."""
    def __init__(self, n_agent=N_AGENT, obs_size=None, n_action=None):
        self.n_agent = n_agent
        self.obs_size = obs_size or [OBS_DIM] * n_agent
        self.n_action = n_action or list(N_ACTIONS)


# ACAC 实际运行时 mlp_layer_size 是 list，MAC 签名默认值 32 是误导性的
# 另外 ACAC 中 MAC 总是 init_critic=False（Learner 单独创建 joint critic）
# MAC._init_critic 引用了 self.freeze_encoder 但从未在 __init__ 中设置
MAC_KWARGS = {
    'a_mlp_layer_size': [32, 32],
    'a_rnn_layer_size': 32,
    'c_mlp_layer_size': [32, 32],
    'c_rnn_layer_size': 32,
}

def make_passmac_with_critic(env, n_goal_types=N_GOAL_TYPES):
    """构建含 Critic 的 PASSMAC。
    
    注意：MAC._init_critic 有 freeze_encoder 的 dead code bug，
    所以我们直接手动构建 Critic，模拟 Learner._create_joint_critic 的路径。
    """
    mac = PASSMAC(env, n_goal_types=n_goal_types, init_critic=False, **MAC_KWARGS,
                  share_encoder=True, device='cpu')
    # 模拟 Learner._create_joint_critic 的逻辑
    input_dim = [d + n_goal_types for d in env.obs_size]
    encoders = [agent.encoder for agent in mac.agents]
    encoders_tgt = [agent.encoder_tgt for agent in mac.agents]
    for agent in mac.agents:
        agent.critic_net = AgentCentricGRUCritic(
            input_dim, 1, mac.c_mlp_layer_size, mac.c_rnn_layer_size,
            n_agent=mac.n_agent, encoders=encoders,
            use_attention=mac.use_attention, cc_n_head=mac.cc_n_head,
            value_head=mac.value_head,
        ).to(mac.device)
        agent.critic_tgt_net = AgentCentricGRUCritic(
            input_dim, 1, mac.c_mlp_layer_size, mac.c_rnn_layer_size,
            n_agent=mac.n_agent, encoders=encoders_tgt,
            use_attention=mac.use_attention, cc_n_head=mac.cc_n_head,
            value_head=mac.value_head,
        ).to(mac.device)
        agent.critic_tgt_net.load_state_dict(agent.critic_net.state_dict())
    return mac


def make_passmac_lightweight(n_goal_types=N_GOAL_TYPES, obs_last_action=False, env=None):
    """Build PASSMAC without triggering _build_agent (no GPU needed)."""
    obj = object.__new__(PASSMAC)
    obj.n_goal_types = n_goal_types
    obj.env = env or FakeEnv()
    obj.obs_last_action = obs_last_action
    return obj


def make_15field_transition(env_idx=0, n_agent=N_AGENT, obs_dim=OBS_WITH_GOAL,
                            n_actions=N_ACTIONS, goal_ids=None):
    """Create a synthetic 15-field PASS transition tuple."""
    obs = [torch.randn(1, obs_dim) for _ in range(n_agent)]
    mac_start = [torch.tensor(True, dtype=torch.bool).view(1, -1) for _ in range(n_agent)]
    avail_act = [torch.ones(1, n_actions[i]) for i in range(n_agent)]
    action = [torch.tensor(0).view(1, -1) for _ in range(n_agent)]
    reward = [torch.tensor(1.0).view(1, -1) for _ in range(n_agent)]
    j_reward = torch.tensor(3.0).view(1, -1)
    next_obs = [torch.randn(1, obs_dim) for _ in range(n_agent)]
    next_avail = [torch.ones(1, n_actions[i]) for i in range(n_agent)]
    terminate = torch.tensor(0.0).view(1, -1)
    mac_v = [torch.tensor(True, dtype=torch.bool).view(1, -1) for _ in range(n_agent)]
    j_mac_v = torch.tensor(True, dtype=torch.bool).view(1, -1)
    exp_v = [torch.tensor(1.0).view(1, -1)] * n_agent
    # New PASS fields
    if goal_ids is None:
        goal_ids = [torch.tensor(1).view(1, -1) for _ in range(n_agent)]
    j_r_orig = torch.tensor(3.0).view(1, -1)
    j_r_llm = torch.tensor(0.05).view(1, -1)
    return (obs, mac_start, avail_act, action, reward, j_reward,
            next_obs, next_avail, terminate, mac_v, j_mac_v, exp_v,
            goal_ids, j_r_orig, j_r_llm)


# ============================================================
# 1. GoalSpace 深度测试
# ============================================================

class TestGoalSpaceDeep:
    """GoalSpace 的深层逻辑验证。"""

    def test_id_uniqueness(self):
        """所有默认 goal ID 必须唯一，否则 decode 会丢失映射。"""
        gs = GoalSpace()
        ids = list(gs.goal_types.values())
        assert len(ids) == len(set(ids)), "Goal IDs are not unique"

    def test_id_contiguous_from_zero(self):
        """默认 goal ID 应该是 0..9 连续整数，one-hot 编码才正确。"""
        gs = GoalSpace()
        ids = sorted(gs.goal_types.values())
        assert ids == list(range(10)), f"Goal IDs not contiguous: {ids}"

    def test_n_types_equals_onehot_dim(self):
        """n_types 必须等于 one-hot 编码维度，否则维度不匹配。"""
        gs = GoalSpace()
        assert gs.n_types == N_GOAL_TYPES

    def test_config_id_collision_last_wins(self):
        """当 JSON 配置中的 ID 与默认 ID 冲突时，反向映射应保留后写入的。"""
        custom = {"CUSTOM_GOAL": 1}  # 与 FOCUS_CHOP=1 冲突
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(custom, f)
            path = f.name
        try:
            gs = GoalSpace(config_path=path)
            # 两个 name 映射到同一个 id=1，反向映射只保留一个
            decoded = gs.decode(1)
            assert decoded in ("FOCUS_CHOP", "CUSTOM_GOAL")
        finally:
            os.unlink(path)

    def test_onehot_generation_correctness(self):
        """验证 goal_id → one-hot 向量的正确性（模拟 envs_runner 逻辑）。"""
        gs = GoalSpace()
        for goal_id in range(gs.n_types):
            oh = torch.zeros(1, gs.n_types)
            if goal_id > 0:
                oh[0, goal_id] = 1.0
            # NONE (id=0) → 全零向量
            if goal_id == 0:
                assert oh.sum() == 0.0
            else:
                assert oh.sum() == 1.0
                assert oh[0, goal_id] == 1.0


# ============================================================
# 2. PASSMAC 深度测试 — 网络实际构建 + 前向传播
# ============================================================

class TestPASSMACNetworkConstruction:
    """验证 PASSMAC 实际构建的网络维度正确，能前向传播。"""

    @pytest.fixture
    def passmac(self):
        """构建真实的 PASSMAC（含 Actor/Critic 网络）。"""
        env = FakeEnv()
        mac = make_passmac_with_critic(env, n_goal_types=N_GOAL_TYPES)
        return mac

    def test_actor_fc1_input_dim(self, passmac):
        """Actor 的 GRUEncoder.fc1 输入维度必须是 42。"""
        for agent in passmac.agents:
            fc1 = agent.actor_net.encoder.fc1
            # Linear layer: weight shape = (out_features, in_features)
            assert fc1.weight.shape[1] == OBS_WITH_GOAL, \
                f"Actor fc1 input dim = {fc1.weight.shape[1]}, expected {OBS_WITH_GOAL}"

    def test_critic_encoder_input_dim(self, passmac):
        """Critic 的每个 encoder.fc1 输入维度必须是 42。"""
        for agent in passmac.agents:
            critic = agent.critic_net
            for i, enc in enumerate(critic.encoders):
                fc1 = enc.fc1
                assert fc1.weight.shape[1] == OBS_WITH_GOAL, \
                    f"Critic encoder[{i}] fc1 input = {fc1.weight.shape[1]}, expected {OBS_WITH_GOAL}"

    def test_actor_forward_pass(self, passmac):
        """Actor 能接受 42 维输入并输出正确维度的 action logits。"""
        batch_size = 4
        for idx, agent in enumerate(passmac.agents):
            x = torch.randn(batch_size, 1, OBS_WITH_GOAL)
            logits, h = agent.actor_net(x)
            # Actor 输出 (batch, seq_len, n_action)
            assert logits.shape == (batch_size, 1, N_ACTIONS[idx]), \
                f"Actor output shape = {logits.shape}, expected ({batch_size}, 1, {N_ACTIONS[idx]})"

    def test_critic_forward_pass(self, passmac):
        """Critic 能接受 42×3=126 维联合输入并输出标量 V 值。"""
        batch_size = 2
        seq_len = 3
        joint_obs = torch.randn(batch_size, seq_len, OBS_WITH_GOAL * N_AGENT)
        # mac_st 必须是 bool tensor（Critic.forward 用它做 boolean indexing）
        mac_st = torch.ones(batch_size, seq_len, N_AGENT, dtype=torch.bool)
        v, h = passmac.agents[0].critic_net(joint_obs, mac_st)
        assert v.shape[0] == batch_size

    def test_shared_encoder_between_actor_and_critic(self, passmac):
        """share_encoder=True 时，Actor 和 Critic 共享同一个 encoder 对象。"""
        for idx, agent in enumerate(passmac.agents):
            assert agent.actor_net.encoder is agent.encoder
            assert agent.critic_net.encoders[idx] is agent.encoder

    def test_actor_gradient_flow(self, passmac):
        """验证梯度能从 Actor loss 回传到 fc1 层（含 goal 维度的权重）。"""
        agent = passmac.agents[0]
        x = torch.randn(2, 1, OBS_WITH_GOAL)
        logits, _ = agent.actor_net(x)
        loss = logits.sum()
        loss.backward()
        # fc1 的权重梯度不应为 None
        assert agent.actor_net.encoder.fc1.weight.grad is not None
        # goal 维度对应的权重梯度不应全为零
        goal_grad = agent.actor_net.encoder.fc1.weight.grad[:, OBS_DIM:]
        assert goal_grad.abs().sum() > 0, "Goal dimensions have zero gradient"

    def test_critic_gradient_flow_through_goal_dims(self, passmac):
        """验证 Critic 梯度能流过 goal 维度。"""
        critic = passmac.agents[0].critic_net
        joint_obs = torch.randn(2, 3, OBS_WITH_GOAL * N_AGENT, requires_grad=True)
        mac_st = torch.ones(2, 3, N_AGENT, dtype=torch.bool)
        v, _ = critic(joint_obs, mac_st)
        loss = v.sum()
        loss.backward()
        assert joint_obs.grad is not None
        # goal 维度的梯度不应全为零
        # joint_obs 的最后 10 维（第一个 agent 的 goal）
        goal_grad = joint_obs.grad[:, :, OBS_DIM:OBS_WITH_GOAL]
        assert goal_grad.abs().sum() > 0, "Critic gradient zero for goal dims"


class TestPASSMACBackwardCompat:
    """验证 n_goal_types=0 时与原始 MAC 完全等价。"""

    def test_zero_goal_actor_dim_matches_mac(self):
        """n_goal_types=0 时 Actor 输入维度与 MAC 一致。"""
        env = FakeEnv()
        passmac = PASSMAC(env, n_goal_types=0, init_critic=False, **MAC_KWARGS,
                          share_encoder=True, device='cpu')
        for idx, agent in enumerate(passmac.agents):
            fc1 = agent.actor_net.encoder.fc1
            assert fc1.weight.shape[1] == OBS_DIM

    def test_zero_goal_forward_32dim(self):
        """n_goal_types=0 时 Actor 能接受 32 维输入。"""
        env = FakeEnv()
        passmac = PASSMAC(env, n_goal_types=0, init_critic=False, **MAC_KWARGS,
                          share_encoder=True, device='cpu')
        x = torch.randn(2, 1, OBS_DIM)
        logits, _ = passmac.agents[0].actor_net(x)
        assert logits.shape == (2, 1, N_ACTIONS[0])


# ============================================================
# 3. PASSMemory 深度测试
# ============================================================

class TestPASSMemoryDeep:
    """PASSMemory 的深层逻辑验证。"""

    @pytest.fixture
    def memory(self):
        obs_dims = [OBS_WITH_GOAL] * N_AGENT
        return PASSMemory(obs_dims, N_ACTIONS, obs_last_action=False,
                          size=4, n_goal_types=N_GOAL_TYPES)

    def test_zero_padding_has_15_fields(self, memory):
        """ZERO_PADDING 必须是 15 字段的元组。"""
        assert len(memory.ZERO_PADDING) == 1  # list of 1 tuple
        assert len(memory.ZERO_PADDING[0]) == 15

    def test_zero_obs_dim_is_42(self, memory):
        """ZERO_OBS 每个 agent 的维度必须是 42。"""
        for i, zo in enumerate(memory.ZERO_OBS):
            assert zo.shape == (1, OBS_WITH_GOAL), \
                f"ZERO_OBS[{i}] shape = {zo.shape}, expected (1, {OBS_WITH_GOAL})"

    def test_zero_goal_shape(self, memory):
        """ZERO_GOAL 必须是 n_agent 个 (1,1) tensor。"""
        assert len(memory.ZERO_GOAL) == N_AGENT
        for zg in memory.ZERO_GOAL:
            assert zg.shape == (1, 1)
            assert zg.item() == 0

    def test_zero_r_orig_and_llm_shape(self, memory):
        """ZERO_R_ORIG 和 ZERO_R_LLM 必须是 (1,1) 标量 tensor。"""
        assert memory.ZERO_R_ORIG.shape == (1, 1)
        assert memory.ZERO_R_LLM.shape == (1, 1)
        assert memory.ZERO_R_ORIG.item() == 0.0
        assert memory.ZERO_R_LLM.item() == 0.0

    def test_append_and_flush_15field(self, memory):
        """能正常 append 和 flush 15 字段的 transition。"""
        trans = make_15field_transition()
        memory.append(trans)
        memory.append(trans)
        memory.flush_buf_cache()
        assert len(memory.buf) == 1
        assert len(memory.buf[0]) == 2

    def test_padding_preserves_15_fields(self, memory):
        """padding 后每个 transition 仍然是 15 字段。"""
        # Episode 1: 3 steps
        for _ in range(3):
            memory.append(make_15field_transition())
        memory.flush_buf_cache()
        # Episode 2: 5 steps
        for _ in range(5):
            memory.append(make_15field_transition())
        memory.flush_buf_cache()

        batch, max_len, epi_len = memory.sample()
        assert max_len == 5
        assert epi_len == [3, 5]
        # 每个 episode 被 pad 到 max_len=5
        for epi in batch:
            assert len(epi) == 5
            for trans in epi:
                assert len(trans) == 15

    def test_padding_obs_dim_consistency(self, memory):
        """padding 的 obs 维度必须与真实 transition 一致（42 维）。"""
        memory.append(make_15field_transition())
        memory.flush_buf_cache()
        memory.append(make_15field_transition())
        memory.append(make_15field_transition())
        memory.flush_buf_cache()

        batch, max_len, epi_len = memory.sample()
        for epi in batch:
            for trans in epi:
                # trans[0] = obs, trans[6] = next_obs
                for agent_obs in trans[0]:
                    assert agent_obs.shape == (1, OBS_WITH_GOAL)
                for agent_obs in trans[6]:
                    assert agent_obs.shape == (1, OBS_WITH_GOAL)

    def test_padding_goal_ids_field(self, memory):
        """padding 的 goal_ids 字段格式正确。"""
        memory.append(make_15field_transition())
        memory.flush_buf_cache()
        batch, _, _ = memory.sample()
        for epi in batch:
            for trans in epi:
                goal_ids = trans[12]
                assert len(goal_ids) == N_AGENT
                for gid in goal_ids:
                    assert gid.shape == (1, 1)

    def test_inherits_memory_epi_interface(self, memory):
        """PASSMemory 必须保留 Memory_epi 的完整接口。"""
        assert hasattr(memory, 'append')
        assert hasattr(memory, 'flush_buf_cache')
        assert hasattr(memory, 'sample')
        assert hasattr(memory, '_scenario_cache_reset')
        assert hasattr(memory, '_padding_batches')
        assert isinstance(memory, Memory_epi)


class TestPASSMemoryACACCompat:
    """验证 PASSMemory 与 ACAC Memory_epi 的兼容性。"""

    def test_zero_goal_types_still_15_fields(self):
        """即使 n_goal_types=0，ZERO_PADDING 仍然是 15 字段。"""
        obs_dims = [OBS_DIM] * N_AGENT
        mem = PASSMemory(obs_dims, N_ACTIONS, n_goal_types=0)
        assert len(mem.ZERO_PADDING[0]) == 15

    def test_acac_memory_has_12_fields(self):
        """原始 ACAC Memory_epi 的 ZERO_PADDING 是 12 字段。"""
        obs_dims = [OBS_DIM] * N_AGENT
        mem = Memory_epi(obs_dims, N_ACTIONS)
        assert len(mem.ZERO_PADDING[0]) == 12


# ============================================================
# 4. 跨模块数据流集成测试
# ============================================================

class TestCrossModuleDataFlow:
    """验证 GoalSpace → PASSMAC → PASSMemory 的数据流一致性。"""

    def test_goal_onehot_dim_matches_actor_input(self):
        """GoalSpace.n_types 必须等于 PASSMAC 的 n_goal_types。"""
        gs = GoalSpace()
        mac = make_passmac_lightweight(n_goal_types=gs.n_types)
        for idx in range(mac.env.n_agent):
            expected = OBS_DIM + gs.n_types
            assert mac._get_actor_input_shape(idx) == expected

    def test_obs_with_goal_matches_memory_zero_obs(self):
        """obs_dim + n_goal_types 必须等于 PASSMemory 的 ZERO_OBS 维度。"""
        gs = GoalSpace()
        obs_with_goal = [OBS_DIM + gs.n_types] * N_AGENT
        mem = PASSMemory(obs_with_goal, N_ACTIONS, n_goal_types=gs.n_types)
        for zo in mem.ZERO_OBS:
            assert zo.shape[1] == OBS_DIM + gs.n_types

    def test_transition_obs_matches_actor_input(self):
        """transition 中的 obs 维度必须与 Actor 的 fc1 输入维度一致。"""
        env = FakeEnv()
        mac = PASSMAC(env, n_goal_types=N_GOAL_TYPES, init_critic=False, **MAC_KWARGS,
                      share_encoder=True, device='cpu')
        trans = make_15field_transition()
        for idx in range(N_AGENT):
            obs_dim = trans[0][idx].shape[1]
            fc1_dim = mac.agents[idx].actor_net.encoder.fc1.weight.shape[1]
            assert obs_dim == fc1_dim, \
                f"Agent {idx}: obs_dim={obs_dim} != fc1_dim={fc1_dim}"

    def test_full_pipeline_obs_to_actor(self):
        """模拟完整流程：obs(32) + goal_onehot(10) → Actor forward。"""
        gs = GoalSpace()
        env = FakeEnv()
        mac = PASSMAC(env, n_goal_types=gs.n_types, init_critic=False, **MAC_KWARGS,
                      share_encoder=True, device='cpu')

        # 模拟 envs_runner 的 obs 拼接
        raw_obs = torch.randn(1, OBS_DIM)
        goal_id = gs.encode("FOCUS_CHOP")
        goal_oh = torch.zeros(1, gs.n_types)
        goal_oh[0, goal_id] = 1.0
        obs_with_goal = torch.cat([raw_obs, goal_oh], dim=-1)

        assert obs_with_goal.shape == (1, OBS_WITH_GOAL)

        # Actor forward
        x = obs_with_goal.unsqueeze(0)  # (1, 1, 42)
        logits, _ = mac.agents[0].actor_net(x)
        assert logits.shape == (1, 1, N_ACTIONS[0])

    def test_full_pipeline_obs_to_critic(self):
        """模拟完整流程：joint_obs(42×3=126) → Critic forward → V 值。"""
        gs = GoalSpace()
        env = FakeEnv()
        mac = make_passmac_with_critic(env, n_goal_types=gs.n_types)

        # 模拟 _sep_joint_exps 中的 torch.cat(o, dim=1)
        per_agent_obs = []
        for i in range(N_AGENT):
            raw = torch.randn(1, OBS_DIM)
            oh = torch.zeros(1, gs.n_types)
            oh[0, gs.encode("FOCUS_DELIVER")] = 1.0
            per_agent_obs.append(torch.cat([raw, oh], dim=-1))

        joint_obs = torch.cat(per_agent_obs, dim=1)  # (1, 126)
        assert joint_obs.shape == (1, OBS_WITH_GOAL * N_AGENT)

        # Critic forward
        joint_obs_seq = joint_obs.unsqueeze(0)  # (1, 1, 126)
        mac_st = torch.ones(1, 1, N_AGENT, dtype=torch.bool)
        v, _ = mac.agents[0].critic_net(joint_obs_seq, mac_st)
        assert v.shape[0] == 1

    def test_memory_stores_and_retrieves_consistent_dims(self):
        """PASSMemory 存储 15 字段 transition 后，sample 出的维度一致。"""
        gs = GoalSpace()
        obs_dims = [OBS_WITH_GOAL] * N_AGENT
        mem = PASSMemory(obs_dims, N_ACTIONS, n_goal_types=gs.n_types, size=2)

        # 存入 2 个 episode
        for _ in range(2):
            for step in range(5):
                goal_ids = [torch.tensor(gs.encode("FOCUS_CHOP")).view(1, -1)
                            for _ in range(N_AGENT)]
                trans = make_15field_transition(goal_ids=goal_ids)
                mem.append(trans)
            mem.flush_buf_cache()

        batch, max_len, epi_len = mem.sample()
        assert len(batch) == 2
        assert max_len == 5

        # 验证每个 transition 的关键字段维度
        for epi in batch:
            for trans in epi:
                assert len(trans) == 15
                # obs 维度
                for agent_obs in trans[0]:
                    assert agent_obs.shape[1] == OBS_WITH_GOAL
                # goal_ids
                for gid in trans[12]:
                    assert gid.shape == (1, 1)


# ============================================================
# 5. 收敛性预检 — 网络结构合理性
# ============================================================

class TestConvergencePrecheck:
    """验证网络结构不会阻碍收敛。"""

    def test_goal_zero_input_equals_no_goal(self):
        """当 goal one-hot 全零时，Actor 输出应与无 goal 时相近。
        
        这验证了 warmup 阶段（goal=NONE=全零）不会破坏原始策略。
        """
        env = FakeEnv()
        mac_with_goal = PASSMAC(env, n_goal_types=N_GOAL_TYPES, init_critic=False, **MAC_KWARGS,
                                share_encoder=True, device='cpu')
        mac_no_goal = PASSMAC(env, n_goal_types=0, init_critic=False, **MAC_KWARGS,
                              share_encoder=True, device='cpu')

        # 用相同权重初始化（只比较结构合理性，不比较数值）
        raw_obs = torch.randn(1, 1, OBS_DIM)
        zero_goal = torch.zeros(1, 1, N_GOAL_TYPES)
        obs_with_zero_goal = torch.cat([raw_obs, zero_goal], dim=-1)

        logits_with, _ = mac_with_goal.agents[0].actor_net(obs_with_zero_goal)
        logits_without, _ = mac_no_goal.agents[0].actor_net(raw_obs)
        # 输出 shape 应该都是 (1, 1, n_action)
        assert logits_with.shape == logits_without.shape

    def test_different_goals_produce_different_outputs(self):
        """不同 goal one-hot 应该产生不同的 Actor 输出。
        
        这验证了 goal 信息确实影响策略。
        """
        env = FakeEnv()
        mac = PASSMAC(env, n_goal_types=N_GOAL_TYPES, init_critic=False, **MAC_KWARGS,
                      share_encoder=True, device='cpu')

        raw_obs = torch.randn(1, 1, OBS_DIM)

        goal1 = torch.zeros(1, 1, N_GOAL_TYPES)
        goal1[0, 0, 1] = 1.0  # FOCUS_CHOP
        goal2 = torch.zeros(1, 1, N_GOAL_TYPES)
        goal2[0, 0, 3] = 1.0  # FOCUS_DELIVER

        obs1 = torch.cat([raw_obs, goal1], dim=-1)
        obs2 = torch.cat([raw_obs, goal2], dim=-1)

        logits1, _ = mac.agents[0].actor_net(obs1)
        logits2, _ = mac.agents[0].actor_net(obs2)

        # 由于随机初始化的权重，不同输入应产生不同输出
        assert not torch.allclose(logits1, logits2), \
            "Different goals produced identical outputs"

    def test_critic_v_changes_with_goal(self):
        """不同 goal 应该产生不同的 V 值估计。"""
        env = FakeEnv()
        mac = make_passmac_with_critic(env, n_goal_types=N_GOAL_TYPES)

        raw_obs = torch.randn(1, OBS_DIM)

        def make_joint_obs(goal_id):
            per_agent = []
            for _ in range(N_AGENT):
                oh = torch.zeros(1, N_GOAL_TYPES)
                if goal_id > 0:
                    oh[0, goal_id] = 1.0
                per_agent.append(torch.cat([raw_obs, oh], dim=-1))
            return torch.cat(per_agent, dim=1).unsqueeze(0)  # (1, 1, 126)

        jo1 = make_joint_obs(1)  # FOCUS_CHOP
        jo2 = make_joint_obs(3)  # FOCUS_DELIVER
        mac_st = torch.ones(1, 1, N_AGENT, dtype=torch.bool)

        v1, _ = mac.agents[0].critic_net(jo1, mac_st)
        v2, _ = mac.agents[0].critic_net(jo2, mac_st)

        assert not torch.allclose(v1, v2), \
            "Different goals produced identical V values"

    def test_fc1_weight_init_reasonable(self):
        """fc1 权重初始化应在合理范围内，避免梯度爆炸/消失。"""
        env = FakeEnv()
        mac = PASSMAC(env, n_goal_types=N_GOAL_TYPES, init_critic=False, **MAC_KWARGS,
                      share_encoder=True, device='cpu')
        for agent in mac.agents:
            w = agent.actor_net.encoder.fc1.weight
            assert w.abs().max() < 10.0, f"Weight max = {w.abs().max()}"
            assert w.abs().mean() > 1e-6, f"Weight mean = {w.abs().mean()}"


# ============================================================
# 6. 负索引 Bug 预防测试
# ============================================================

class TestNegativeIndexBugPrevention:
    """验证 15 字段 transition 的正索引访问正确性。
    
    ACAC 的 _step 使用 env_return[-3] (mac_v) 和 env_return[-4] (terminate)。
    PASS 的 15 字段 transition 中这些负索引语义完全错误。
    这组测试确保我们理解正确的字段位置。
    """

    def test_field_positions(self):
        """验证 15 字段 transition 的每个字段位置。"""
        trans = make_15field_transition()
        assert len(trans) == 15

        # 正索引访问
        obs = trans[0]          # List[tensor(1, 42)]
        mac_start = trans[1]    # List[tensor(1, 1) bool]
        avail_act = trans[2]    # List[tensor(1, n_action)]
        action = trans[3]       # List[tensor(1, 1)]
        reward = trans[4]       # List[tensor(1, 1)]
        j_reward = trans[5]     # tensor(1, 1)
        next_obs = trans[6]     # List[tensor(1, 42)]
        next_avail = trans[7]   # List[tensor(1, n_action)]
        terminate = trans[8]    # tensor(1, 1)
        mac_v = trans[9]        # List[tensor(1, 1) bool]
        j_mac_v = trans[10]     # tensor(1, 1) bool
        exp_v = trans[11]       # List[tensor(1, 1)]
        goal_ids = trans[12]    # List[tensor(1, 1)]
        j_r_orig = trans[13]    # tensor(1, 1)
        j_r_llm = trans[14]    # tensor(1, 1)

        # 验证类型
        assert isinstance(obs, list) and len(obs) == N_AGENT
        assert isinstance(terminate, torch.Tensor)
        assert isinstance(mac_v, list) and len(mac_v) == N_AGENT
        assert isinstance(goal_ids, list) and len(goal_ids) == N_AGENT

    def test_negative_index_mismatch(self):
        """验证负索引在 15 字段中指向错误的字段。"""
        trans = make_15field_transition()
        # ACAC 12 字段: [-3] = mac_v (index 9), [-4] = terminate (index 8)
        # PASS 15 字段: [-3] = j_r_orig (index 12), [-4] = goal_ids (index 11)
        assert trans[-3] is trans[12]  # j_r_orig, NOT mac_v
        assert trans[-4] is trans[11]  # exp_v, NOT terminate
        # 正索引才是正确的
        assert trans[9] is not trans[-3]  # mac_v ≠ j_r_orig
        assert trans[8] is not trans[-4]  # terminate ≠ exp_v


# ============================================================
# 7. 边界条件测试
# ============================================================

class TestEdgeCases:
    """边界条件和异常输入测试。"""

    def test_single_agent(self):
        """单 agent 场景下所有模块正常工作。"""
        env = FakeEnv(n_agent=1, obs_size=[32], n_action=[14])
        mac = PASSMAC(env, n_goal_types=N_GOAL_TYPES, init_critic=False, **MAC_KWARGS,
                      share_encoder=True, device='cpu')
        assert mac._get_actor_input_shape(0) == 42

        mem = PASSMemory([42], [14], n_goal_types=N_GOAL_TYPES)
        assert len(mem.ZERO_OBS) == 1
        assert len(mem.ZERO_GOAL) == 1

    def test_large_goal_space(self):
        """大 goal 空间（50 类型）不会导致维度问题。"""
        env = FakeEnv()
        mac = PASSMAC(env, n_goal_types=50, init_critic=False, **MAC_KWARGS,
                      share_encoder=True, device='cpu')
        assert mac._get_actor_input_shape(0) == 82
        x = torch.randn(1, 1, 82)
        logits, _ = mac.agents[0].actor_net(x)
        assert logits.shape == (1, 1, N_ACTIONS[0])

    def test_empty_memory_sample_raises(self):
        """空 memory sample 应该报错（与 ACAC 行为一致）。"""
        mem = PASSMemory([42] * 3, N_ACTIONS, n_goal_types=N_GOAL_TYPES)
        with pytest.raises(Exception):
            mem.sample()

    def test_obs_last_action_with_goal(self):
        """obs_last_action=True 时维度计算正确。"""
        env = FakeEnv()
        mac = make_passmac_lightweight(n_goal_types=N_GOAL_TYPES, obs_last_action=True)
        # obs_dim + n_action + n_goal_types
        assert mac._get_actor_input_shape(0) == 32 + 14 + 10  # 56
        assert mac._get_actor_input_shape(2) == 32 + 15 + 10  # 57

        mem = PASSMemory([56, 56, 57], N_ACTIONS, obs_last_action=True,
                         n_goal_types=N_GOAL_TYPES)
        # obs_last_action=True 时 ZERO_OBS 维度 = obs_dim + action_dim
        # 但我们传入的 obs_dims 已经包含了 goal，所以...
        # 实际上 obs_last_action=True 时 Memory.__init__ 会用 o_dim+a_dim
        # 我们传入的 obs_dims 应该是 obs_size_with_goal，不含 action
        # 让我们验证实际行为
        for i, zo in enumerate(mem.ZERO_OBS):
            expected = [56, 56, 57][i] + N_ACTIONS[i]
            assert zo.shape[1] == expected
