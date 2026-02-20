"""
Goal集成验证测试：验证Critic能正确使用Goal信息
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from acac.acac_marl.cores.acac.models import GoalConditionedGRUCritic

def test_critic_with_goal():
    """测试Goal-Conditioned Critic的forward"""
    print("\n" + "=" * 80)
    print("测试 Goal-Conditioned Critic")
    print("=" * 80)
    
    batch_size = 4
    trace_len = 10
    n_agent = 2
    obs_dim_per_agent = 10
    
    # 创建模型
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim_per_agent,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32,
        n_agent=n_agent,
        use_attention=True,
        cc_n_head=2,
        value_head="concat"
    )
    
    # 创建输入 - concatenated observations
    x = torch.randn(batch_size, trace_len, obs_dim_per_agent * n_agent)
    v = torch.ones(batch_size, trace_len, n_agent)  # validity mask
    all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))
    
    print(f"  输入shape:")
    print(f"    x: {x.shape}")
    print(f"    v: {v.shape}")
    print(f"    all_goal_indices: {all_goal_indices.shape}")
    
    # Forward
    try:
        state_value, _ = critic(x, v, all_goal_indices)
        print(f"  输出shape:")
        print(f"    state_value: {state_value.shape}")
        print(f"✓ Critic forward成功")
        return True
    except Exception as e:
        print(f"✗ Critic forward失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_critic_gradient():
    """测试Goal embedding的梯度"""
    print("\n" + "=" * 80)
    print("测试 Goal Embedding 梯度")
    print("=" * 80)
    
    batch_size = 4
    trace_len = 10
    n_agent = 2
    obs_dim_per_agent = 10
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim_per_agent,
        output_dim=1,
        goal_dim=64,
        num_goals=12,
        mlp_layer_size=[32, 32],
        rnn_layer_size=32,
        n_agent=n_agent,
        use_attention=True
    )
    
    x = torch.randn(batch_size, trace_len, obs_dim_per_agent * n_agent)
    v = torch.ones(batch_size, trace_len, n_agent)
    all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))
    
    # Forward + backward
    state_value, _ = critic(x, v, all_goal_indices)
    loss = state_value.mean()
    loss.backward()
    
    # 检查goal embedding的梯度
    goal_emb_grad = critic.goal_embedding.embedding.weight.grad
    
    if goal_emb_grad is not None:
        print(f"  Goal embedding梯度shape: {goal_emb_grad.shape}")
        print(f"  梯度范数: {goal_emb_grad.norm().item():.6f}")
        print(f"✓ Goal embedding有梯度")
        return True
    else:
        print(f"✗ Goal embedding没有梯度")
        return False


def main():
    print("\n" + "=" * 80)
    print("Goal集成验证测试")
    print("=" * 80)
    
    results = []
    results.append(("Critic forward", test_critic_with_goal()))
    results.append(("Goal梯度", test_critic_gradient()))
    
    print("\n" + "=" * 80)
    print("测试总结")
    print("=" * 80)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:25s}: {status}")
    
    all_passed = all(r[1] for r in results)
    
    print("=" * 80)
    if all_passed:
        print("\n✓✓✓ Critic集成测试通过！✓✓✓\n")
        return 0
    else:
        print("\n✗✗✗ 部分测试失败！✗✗✗\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
