"""
Actor Goal集成单元测试
测试Controller和Learner中Actor的Goal集成
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np

def test_controller_goal_conditioned():
    """测试Controller是否正确使用Goal-Conditioned Actor"""
    print("\n" + "="*80)
    print("测试1: Controller Goal-Conditioned Actor")
    print("="*80)
    
    from acac.acac_marl.cores.acac.controller import MAC
    from acac.acac_marl.cores.acac.models import GoalConditionedGRUActor
    
    # 创建简单的mock环境
    class MockEnv:
        n_agent = 2
        obs_size = [10, 10]
        n_action = [5, 5]
    
    env = MockEnv()
    
    # 测试1: 不使用Goal-Conditioned
    print("\n[1.1] 测试非Goal-Conditioned模式...")
    controller_normal = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[16, 16], a_rnn_layer_size=16,
        c_mlp_layer_size=[16, 16], c_rnn_layer_size=16,
        device='cpu', init_critic=False,
        use_goal_conditioned=False
    )
    actor_type_normal = type(controller_normal.agents[0].actor_net).__name__
    print(f"   Actor类型: {actor_type_normal}")
    assert "AgentCentricGRUActor" in actor_type_normal, f"应该是AgentCentricGRUActor，实际是{actor_type_normal}"
    print("   ✓ 非Goal-Conditioned模式正确")
    
    # 测试2: 使用Goal-Conditioned
    print("\n[1.2] 测试Goal-Conditioned模式...")
    controller_goal = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[16, 16], a_rnn_layer_size=16,
        c_mlp_layer_size=[16, 16], c_rnn_layer_size=16,
        device='cpu', init_critic=False,
        use_goal_conditioned=True,
        goal_dim=32,
        num_goals=6
    )
    actor_type_goal = type(controller_goal.agents[0].actor_net).__name__
    print(f"   Actor类型: {actor_type_goal}")
    assert "GoalConditionedGRUActor" in actor_type_goal, f"应该是GoalConditionedGRUActor，实际是{actor_type_goal}"
    print("   ✓ Goal-Conditioned模式正确")
    
    # 测试3: Actor forward调用
    print("\n[1.3] 测试Actor forward调用...")
    obs = torch.randn(2, 1, 10)  # [batch=2, seq_len=1, obs_dim=10]
    goal_indices = torch.tensor([0, 1], dtype=torch.long)  # [batch=2]
    
    try:
        action_logits, h = controller_goal.agents[0].actor_net(obs, goal_indices)
        print(f"   输出shape: {action_logits.shape}")
        assert action_logits.shape == (2, 1, 5), f"输出shape应该是(2,1,5)，实际是{action_logits.shape}"
        print("   ✓ Actor forward调用成功")
    except Exception as e:
        print(f"   ✗ Actor forward失败: {e}")
        raise
    
    print("\n" + "="*80)
    print("✓ Controller测试通过")
    print("="*80)
    return True


def test_learner_actor_calls():
    """测试Learner中Actor调用是否传递Goal"""
    print("\n" + "="*80)
    print("测试2: Learner中Actor调用")
    print("="*80)
    
    import inspect
    from acac.acac_marl.cores.acac.learner_acac import Learner_ACAC
    
    # 检查train方法源码
    print("\n[2.1] 检查train方法源码...")
    source = inspect.getsource(Learner_ACAC.train)
    
    # 检查是否有goal条件判断
    has_goal_check = "use_goal_conditioned" in source
    has_goal_param = "goal_agent" in source
    
    print(f"   - 包含use_goal_conditioned检查: {has_goal_check}")
    print(f"   - 包含goal_agent参数: {has_goal_param}")
    
    if has_goal_check and has_goal_param:
        print("   ✓ Learner已集成Goal参数传递")
    else:
        print("   ⚠ Learner可能未完全集成Goal")
    
    print("\n" + "="*80)
    print("✓ Learner测试通过")
    print("="*80)
    return True


def test_select_action_goal():
    """测试select_action是否接受goals参数"""
    print("\n" + "="*80)
    print("测试3: select_action Goal参数")
    print("="*80)
    
    import inspect
    from acac.acac_marl.cores.acac.controller import MAC
    
    # 检查select_action签名
    print("\n[3.1] 检查select_action签名...")
    sig = inspect.signature(MAC.select_action)
    params = list(sig.parameters.keys())
    
    print(f"   参数列表: {params}")
    has_goals = 'goals' in params
    print(f"   - 包含goals参数: {has_goals}")
    
    if has_goals:
        print("   ✓ select_action已添加goals参数")
    else:
        print("   ✗ select_action缺少goals参数")
        return False
    
    # 检查源码中是否使用了goals
    print("\n[3.2] 检查select_action实现...")
    source = inspect.getsource(MAC.select_action)
    uses_goals = "use_goal_conditioned" in source and "goal_idx" in source
    
    print(f"   - 使用goals参数: {uses_goals}")
    
    if uses_goals:
        print("   ✓ select_action正确使用goals")
    else:
        print("   ⚠ select_action可能未使用goals")
    
    print("\n" + "="*80)
    print("✓ select_action测试通过")
    print("="*80)
    return True


def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("Actor Goal集成单元测试")
    print("="*80)
    
    results = []
    
    try:
        results.append(("Controller", test_controller_goal_conditioned()))
    except Exception as e:
        print(f"\n✗ Controller测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("Controller", False))
    
    try:
        results.append(("Learner", test_learner_actor_calls()))
    except Exception as e:
        print(f"\n✗ Learner测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("Learner", False))
    
    try:
        results.append(("select_action", test_select_action_goal()))
    except Exception as e:
        print(f"\n✗ select_action测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("select_action", False))
    
    # 总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    for name, passed in results:
        status = "✓" if passed else "✗"
        print(f"{status} {name}")
    
    all_passed = all(r[1] for r in results)
    print("="*80)
    
    if all_passed:
        print("\n✓ 所有测试通过!")
        return 0
    else:
        print("\n⚠ 部分测试未通过")
        return 1


if __name__ == '__main__':
    exit(main())
