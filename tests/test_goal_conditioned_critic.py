"""Test Goal-Conditioned Critic"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from acac.acac_marl.cores.acac.models import AgentCentricGRUCritic, GoalConditionedGRUCritic
from pass_framework.goal_space import GoalSpace


def test_goal_conditioned_critic_initialization():
    """测试 GoalConditionedCritic 初始化"""
    print("=" * 60)
    print("测试 GoalConditionedCritic 初始化")
    print("=" * 60)
    
    obs_dim = 100
    n_agent = 2
    goal_dim = 64
    num_goals = 12
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=goal_dim,
        num_goals=num_goals,
        n_agent=n_agent,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32
    )
    
    print(f"✓ GoalConditionedCritic 初始化成功")
    print(f"  - 观测维度: {obs_dim}")
    print(f"  - 智能体数量: {n_agent}")
    print(f"  - Goal 维度: {goal_dim}")
    print(f"  - Goal 数量: {num_goals}")
    print(f"  - 参数总量: {sum(p.numel() for p in critic.parameters()):,}")
    print()
    
    return critic


def test_forward_pass():
    """测试前向传播"""
    print("=" * 60)
    print("测试前向传播")
    print("=" * 60)
    
    batch_size = 8
    trace_len = 5
    n_agent = 2
    obs_dim = 100
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        n_agent=n_agent
    )
    
    # 输入
    x = torch.randn(batch_size, trace_len, n_agent * obs_dim)
    v = torch.ones(batch_size, trace_len, n_agent)
    all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))
    
    # 前向传播
    state_value, h = critic(x, v, all_goal_indices)
    
    print(f"  输入 x shape: {x.shape}")
    print(f"  输入 v shape: {v.shape}")
    print(f"  输入 all_goal_indices shape: {all_goal_indices.shape}")
    print(f"  输出 state_value shape: {state_value.shape}")
    print(f"  输出 hidden state shape: {h.shape if h is not None else None}")
    
    assert state_value.shape == (batch_size, trace_len, 1), \
        f"期望 shape ({batch_size}, {trace_len}, 1), 得到 {state_value.shape}"
    print(f"✓ 输出维度正确")
    print()


def test_different_goals_produce_different_values():
    """测试不同 Goal 产生不同的价值估计"""
    print("=" * 60)
    print("测试不同 Goal 产生不同的价值估计")
    print("=" * 60)
    
    batch_size = 1
    trace_len = 1
    n_agent = 2
    obs_dim = 100
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        n_agent=n_agent
    )
    
    # 固定观测
    x = torch.randn(batch_size, trace_len, n_agent * obs_dim)
    v = torch.ones(batch_size, trace_len, n_agent)
    
    # 不同的 Goal 组合
    goals_1 = torch.tensor([[[0, 0]]])  # 两个智能体都是 Goal 0
    goals_2 = torch.tensor([[[1, 2]]])  # 智能体 0 是 Goal 1，智能体 1 是 Goal 2
    
    # 前向传播
    value_1, _ = critic(x, v, goals_1)
    value_2, _ = critic(x, v, goals_2)
    
    # 检查是否不同
    is_different = not torch.allclose(value_1, value_2, atol=1e-3)
    
    print(f"  Goal 组合 1 [0, 0] 价值: {value_1.item():.4f}")
    print(f"  Goal 组合 2 [1, 2] 价值: {value_2.item():.4f}")
    print(f"  价值估计是否不同: {is_different}")
    
    assert is_different, "不同的 Goal 组合应该产生不同的价值估计"
    print(f"✓ 不同 Goal 产生不同价值估计")
    print()


def test_gradient_flow():
    """测试梯度反向传播"""
    print("=" * 60)
    print("测试梯度反向传播")
    print("=" * 60)
    
    batch_size = 4
    trace_len = 3
    n_agent = 2
    obs_dim = 100
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        n_agent=n_agent
    )
    
    # 输入
    x = torch.randn(batch_size, trace_len, n_agent * obs_dim)
    v = torch.ones(batch_size, trace_len, n_agent)
    all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))
    
    # 前向传播
    state_value, h = critic(x, v, all_goal_indices)
    
    # 计算损失
    target_value = torch.randn(batch_size, trace_len, 1)
    loss = nn.MSELoss()(state_value, target_value)
    
    # 反向传播
    loss.backward()
    
    # 检查梯度
    has_grad = True
    for name, param in critic.named_parameters():
        # 跳过 transformer 的 wte (word token embedding)，因为我们使用 inputs_embeds
        if 'wte' in name:
            continue
        if param.grad is None:
            print(f"  ✗ {name} 没有梯度")
            has_grad = False
    
    assert has_grad, "所有参数都应该有梯度"
    print(f"✓ 所有参数都有梯度")
    
    # 检查 Goal embedding 的梯度
    goal_emb_grad = critic.goal_embedding.embedding.weight.grad
    print(f"  Goal embedding 梯度 shape: {goal_emb_grad.shape}")
    print(f"  Goal embedding 梯度范数: {goal_emb_grad.norm().item():.6f}")
    assert goal_emb_grad is not None, "Goal embedding 应该有梯度"
    print(f"✓ Goal embedding 梯度正常")
    print()


def test_with_time_embedding():
    """测试带时间嵌入的前向传播"""
    print("=" * 60)
    print("测试带时间嵌入的前向传播")
    print("=" * 60)
    
    batch_size = 4
    trace_len = 5
    n_agent = 2
    obs_dim = 100
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        n_agent=n_agent,
        use_time_emb=True,
        time_emb_dim=4
    )
    
    # 输入
    x = torch.randn(batch_size, trace_len, n_agent * obs_dim)
    v = torch.ones(batch_size, trace_len, n_agent)
    all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))
    time_emb = torch.arange(trace_len).unsqueeze(0).expand(batch_size, -1)
    
    # 前向传播
    state_value, h = critic(x, v, all_goal_indices, time_emb=time_emb)
    
    print(f"  输入 x shape: {x.shape}")
    print(f"  输入 all_goal_indices shape: {all_goal_indices.shape}")
    print(f"  输入 time_emb shape: {time_emb.shape}")
    print(f"  输出 state_value shape: {state_value.shape}")
    
    assert state_value.shape == (batch_size, trace_len, 1)
    print(f"✓ 带时间嵌入的前向传播正常")
    print()


def test_different_value_heads():
    """测试不同的 value head 类型"""
    print("=" * 60)
    print("测试不同的 value head 类型")
    print("=" * 60)
    
    batch_size = 4
    trace_len = 3
    n_agent = 2
    obs_dim = 100
    
    value_heads = ["concat", "share_linear_add", "add_linear", "mean_linear", "max_linear", "min_linear"]
    
    for value_head in value_heads:
        critic = GoalConditionedGRUCritic(
            input_dim=obs_dim,
            output_dim=1,
            goal_dim=64,
            num_goals=12,
            n_agent=n_agent,
            value_head=value_head
        )
        
        x = torch.randn(batch_size, trace_len, n_agent * obs_dim)
        v = torch.ones(batch_size, trace_len, n_agent)
        all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))
        
        state_value, h = critic(x, v, all_goal_indices)
        
        assert state_value.shape == (batch_size, trace_len, 1), \
            f"value_head={value_head} 输出维度错误"
        print(f"  ✓ value_head='{value_head}' 正常")
    
    print(f"✓ 所有 value head 类型都正常")
    print()


def test_comparison_with_original_critic():
    """对比原始 Critic 和 Goal-Conditioned Critic"""
    print("=" * 60)
    print("对比原始 Critic 和 Goal-Conditioned Critic")
    print("=" * 60)
    
    obs_dim = 100
    n_agent = 2
    
    # 原始 Critic
    original_critic = AgentCentricGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        n_agent=n_agent,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32
    )
    
    # Goal-Conditioned Critic
    gc_critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        n_agent=n_agent,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32
    )
    
    original_params = sum(p.numel() for p in original_critic.parameters())
    gc_params = sum(p.numel() for p in gc_critic.parameters())
    
    print(f"  原始 Critic 参数量: {original_params:,}")
    print(f"  Goal-Conditioned Critic 参数量: {gc_params:,}")
    print(f"  增加的参数量: {gc_params - original_params:,}")
    print(f"  参数增加比例: {(gc_params - original_params) / original_params * 100:.2f}%")
    print()


def test_integration_with_goal_space():
    """集成测试：与 GoalSpace 配合使用"""
    print("=" * 60)
    print("集成测试：与 GoalSpace 配合使用")
    print("=" * 60)
    
    # 初始化 GoalSpace
    goal_space = GoalSpace(goal_dim=64)
    
    # 初始化 Critic
    n_agent = 2
    critic = GoalConditionedGRUCritic(
        input_dim=100,
        output_dim=1,
        goal_dim=goal_space.goal_dim,
        num_goals=goal_space.num_goals,
        n_agent=n_agent
    )
    
    # 通过名称获取 Goal 索引
    goal_names = ["Chop_Ingredient", "Deliver_Dish"]
    goal_indices = [goal_space.get_goal_index(name) for name in goal_names]
    
    # 前向传播
    x = torch.randn(1, 1, n_agent * 100)
    v = torch.ones(1, 1, n_agent)
    all_goal_indices = torch.tensor([[goal_indices]])
    
    state_value, h = critic(x, v, all_goal_indices)
    
    print(f"  Goal 名称: {goal_names}")
    print(f"  Goal 索引: {goal_indices}")
    print(f"  状态价值: {state_value.item():.4f}")
    print(f"✓ 与 GoalSpace 集成正常")
    print()


def test_multi_agent_different_goals():
    """测试多智能体不同 Goal 组合"""
    print("=" * 60)
    print("测试多智能体不同 Goal 组合")
    print("=" * 60)
    
    batch_size = 1
    trace_len = 1
    n_agent = 3
    obs_dim = 100
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        n_agent=n_agent
    )
    
    # 固定观测
    x = torch.randn(batch_size, trace_len, n_agent * obs_dim)
    v = torch.ones(batch_size, trace_len, n_agent)
    
    # 测试不同的 Goal 组合
    goal_combinations = [
        [0, 0, 0],  # 所有智能体相同 Goal
        [0, 1, 2],  # 所有智能体不同 Goal
        [1, 1, 2],  # 部分智能体相同 Goal
    ]
    
    values = []
    for goals in goal_combinations:
        all_goal_indices = torch.tensor([[goals]])
        value, _ = critic(x, v, all_goal_indices)
        values.append(value.item())
        print(f"  Goal 组合 {goals}: 价值 = {value.item():.4f}")
    
    # 检查不同组合产生不同价值
    assert len(set([round(v, 3) for v in values])) > 1, "不同 Goal 组合应该产生不同价值"
    print(f"✓ 多智能体不同 Goal 组合测试通过")
    print()


def main():
    print("\n" + "=" * 60)
    print("Goal-Conditioned Critic 测试")
    print("=" * 60 + "\n")
    
    try:
        # 基础测试
        test_goal_conditioned_critic_initialization()
        test_forward_pass()
        
        # 功能测试
        test_different_goals_produce_different_values()
        test_gradient_flow()
        test_with_time_embedding()
        test_different_value_heads()
        
        # 对比和集成测试
        test_comparison_with_original_critic()
        test_integration_with_goal_space()
        test_multi_agent_different_goals()
        
        print("=" * 60)
        print("✓✓✓ 所有测试通过! ✓✓✓")
        print("=" * 60)
        print("\n验证点检查:")
        print("  [✓] Critic 能接收多智能体 Goal 输入")
        print("  [✓] 网络维度匹配正确")
        print("  [✓] 梯度能正常反向传播")
        print("  [✓] 不同 Goal 产生不同价值估计")
        print("  [✓] 支持时间嵌入")
        print("  [✓] 支持多种 value head 类型")
        print("  [✓] 与 GoalSpace 集成正常")
        print("\nPHASE1 任务 2.2 完成! ✓")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
