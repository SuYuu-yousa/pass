"""Test Goal-Conditioned Actor"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from acac.acac_marl.cores.acac.models import AgentCentricGRUActor, GoalConditionedGRUActor
from pass_framework.goal_space import GoalSpace


def test_goal_conditioned_actor_initialization():
    """测试 GoalConditionedActor 初始化"""
    print("=" * 60)
    print("测试 GoalConditionedActor 初始化")
    print("=" * 60)
    
    obs_dim = 100
    action_dim = 10
    goal_dim = 64
    num_goals = 12
    
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=goal_dim,
        num_goals=num_goals,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32
    )
    
    print(f"✓ GoalConditionedActor 初始化成功")
    print(f"  - 观测维度: {obs_dim}")
    print(f"  - 动作维度: {action_dim}")
    print(f"  - Goal 维度: {goal_dim}")
    print(f"  - Goal 数量: {num_goals}")
    print(f"  - 参数总量: {sum(p.numel() for p in actor.parameters())}")
    print()
    
    return actor


def test_forward_pass_single_step():
    """测试单步前向传播"""
    print("=" * 60)
    print("测试单步前向传播")
    print("=" * 60)
    
    batch_size = 32
    seq_len = 1
    obs_dim = 100
    action_dim = 10
    
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=64,
        num_goals=12
    )
    
    # 输入
    obs = torch.randn(batch_size, seq_len, obs_dim)
    goal_indices = torch.randint(0, 12, (batch_size,))
    
    # 前向传播
    action_logits, h = actor(obs, goal_indices)
    
    print(f"  输入 obs shape: {obs.shape}")
    print(f"  输入 goal_indices shape: {goal_indices.shape}")
    print(f"  输出 action_logits shape: {action_logits.shape}")
    print(f"  输出 hidden state shape: {h.shape}")
    
    assert action_logits.shape == (batch_size, seq_len, action_dim), \
        f"期望 shape ({batch_size}, {seq_len}, {action_dim}), 得到 {action_logits.shape}"
    print(f"✓ 输出维度正确")
    
    # 检查是否是 log probabilities
    probs = torch.exp(action_logits)
    prob_sum = probs.sum(dim=-1)
    print(f"  概率和: {prob_sum[0, 0].item():.4f} (应接近 1.0)")
    assert torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5), "概率和应该为 1"
    print(f"✓ 输出是有效的 log probabilities")
    print()


def test_forward_pass_sequence():
    """测试序列前向传播"""
    print("=" * 60)
    print("测试序列前向传播")
    print("=" * 60)
    
    batch_size = 16
    seq_len = 10
    obs_dim = 100
    action_dim = 10
    
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=64,
        num_goals=12
    )
    
    # 输入（序列）
    obs = torch.randn(batch_size, seq_len, obs_dim)
    goal_indices = torch.randint(0, 12, (batch_size, seq_len))
    
    # 前向传播
    action_logits, h = actor(obs, goal_indices)
    
    print(f"  输入 obs shape: {obs.shape}")
    print(f"  输入 goal_indices shape: {goal_indices.shape}")
    print(f"  输出 action_logits shape: {action_logits.shape}")
    
    assert action_logits.shape == (batch_size, seq_len, action_dim), \
        f"期望 shape ({batch_size}, {seq_len}, {action_dim}), 得到 {action_logits.shape}"
    print(f"✓ 序列输出维度正确")
    print()


def test_different_goals_produce_different_actions():
    """测试不同 Goal 产生不同的动作分布"""
    print("=" * 60)
    print("测试不同 Goal 产生不同的动作分布")
    print("=" * 60)
    
    batch_size = 1
    seq_len = 1
    obs_dim = 100
    action_dim = 10
    
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=64,
        num_goals=12
    )
    
    # 固定观测
    obs = torch.randn(batch_size, seq_len, obs_dim)
    
    # 不同的 Goal
    goal_0 = torch.tensor([0])
    goal_1 = torch.tensor([1])
    
    # 前向传播
    action_logits_0, _ = actor(obs, goal_0, test_mode=True)
    action_logits_1, _ = actor(obs, goal_1, test_mode=True)
    
    # 检查是否不同
    is_different = not torch.allclose(action_logits_0, action_logits_1, atol=1e-3)
    
    print(f"  Goal 0 动作分布: {torch.exp(action_logits_0[0, 0, :5]).detach().numpy()}")
    print(f"  Goal 1 动作分布: {torch.exp(action_logits_1[0, 0, :5]).detach().numpy()}")
    print(f"  动作分布是否不同: {is_different}")
    
    assert is_different, "不同的 Goal 应该产生不同的动作分布"
    print(f"✓ 不同 Goal 产生不同动作分布")
    print()


def test_gradient_flow():
    """测试梯度反向传播"""
    print("=" * 60)
    print("测试梯度反向传播")
    print("=" * 60)
    
    batch_size = 8
    seq_len = 5
    obs_dim = 100
    action_dim = 10
    
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=64,
        num_goals=12
    )
    
    # 输入
    obs = torch.randn(batch_size, seq_len, obs_dim)
    goal_indices = torch.randint(0, 12, (batch_size, seq_len))
    
    # 前向传播
    action_logits, h = actor(obs, goal_indices)
    
    # 计算损失
    target_actions = torch.randint(0, action_dim, (batch_size, seq_len))
    loss = nn.CrossEntropyLoss()(
        action_logits.reshape(-1, action_dim),
        target_actions.reshape(-1)
    )
    
    # 反向传播
    loss.backward()
    
    # 检查梯度
    has_grad = True
    for name, param in actor.named_parameters():
        if param.grad is None:
            print(f"  ✗ {name} 没有梯度")
            has_grad = False
    
    assert has_grad, "所有参数都应该有梯度"
    print(f"✓ 所有参数都有梯度")
    
    # 检查 Goal embedding 的梯度
    goal_emb_grad = actor.goal_embedding.embedding.weight.grad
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
    
    batch_size = 16
    seq_len = 5
    obs_dim = 100
    action_dim = 10
    
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=64,
        num_goals=12,
        use_time_emb=True,
        time_emb_dim=4
    )
    
    # 输入
    obs = torch.randn(batch_size, seq_len, obs_dim)
    goal_indices = torch.randint(0, 12, (batch_size, seq_len))
    time_emb = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    
    # 前向传播
    action_logits, h = actor(obs, goal_indices, time_emb=time_emb)
    
    print(f"  输入 obs shape: {obs.shape}")
    print(f"  输入 goal_indices shape: {goal_indices.shape}")
    print(f"  输入 time_emb shape: {time_emb.shape}")
    print(f"  输出 action_logits shape: {action_logits.shape}")
    
    assert action_logits.shape == (batch_size, seq_len, action_dim)
    print(f"✓ 带时间嵌入的前向传播正常")
    print()


def test_comparison_with_original_actor():
    """对比原始 Actor 和 Goal-Conditioned Actor"""
    print("=" * 60)
    print("对比原始 Actor 和 Goal-Conditioned Actor")
    print("=" * 60)
    
    obs_dim = 100
    action_dim = 10
    
    # 原始 Actor
    original_actor = AgentCentricGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32
    )
    
    # Goal-Conditioned Actor
    gc_actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=64,
        num_goals=12,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32
    )
    
    original_params = sum(p.numel() for p in original_actor.parameters())
    gc_params = sum(p.numel() for p in gc_actor.parameters())
    
    print(f"  原始 Actor 参数量: {original_params:,}")
    print(f"  Goal-Conditioned Actor 参数量: {gc_params:,}")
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
    
    # 初始化 Actor
    actor = GoalConditionedGRUActor(
        input_dim=100,
        output_dim=10,
        goal_dim=goal_space.goal_dim,
        num_goals=goal_space.num_goals
    )
    
    # 通过名称获取 Goal 索引
    goal_name = "Chop_Ingredient"
    goal_idx = goal_space.get_goal_index(goal_name)
    
    # 前向传播
    obs = torch.randn(1, 1, 100)
    goal_indices = torch.tensor([goal_idx])
    action_logits, h = actor(obs, goal_indices, test_mode=True)
    
    print(f"  Goal 名称: {goal_name}")
    print(f"  Goal 索引: {goal_idx}")
    print(f"  动作分布: {torch.exp(action_logits[0, 0, :5]).detach().numpy()}")
    print(f"✓ 与 GoalSpace 集成正常")
    print()


def main():
    print("\n" + "=" * 60)
    print("Goal-Conditioned Actor 测试")
    print("=" * 60 + "\n")
    
    try:
        # 基础测试
        test_goal_conditioned_actor_initialization()
        test_forward_pass_single_step()
        test_forward_pass_sequence()
        
        # 功能测试
        test_different_goals_produce_different_actions()
        test_gradient_flow()
        test_with_time_embedding()
        
        # 对比和集成测试
        test_comparison_with_original_actor()
        test_integration_with_goal_space()
        
        print("=" * 60)
        print("✓✓✓ 所有测试通过! ✓✓✓")
        print("=" * 60)
        print("\n验证点检查:")
        print("  [✓] Actor 能接收 Goal 输入")
        print("  [✓] 网络维度匹配正确")
        print("  [✓] 梯度能正常反向传播")
        print("  [✓] 不同 Goal 产生不同策略")
        print("  [✓] 支持时间嵌入")
        print("  [✓] 与 GoalSpace 集成正常")
        print("\nPHASE1 任务 2.1 完成! ✓")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
