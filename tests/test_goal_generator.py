"""
Goal Generator测试
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from pass_framework.goal_generator import (
    StaticGoalGenerator,
    RandomGoalGenerator,
    RoundRobinGoalGenerator,
    ObservationBasedGoalGenerator,
    create_goal_generator
)


def test_static_generator():
    """测试静态Goal生成器"""
    print("\n" + "="*80)
    print("测试1: 静态Goal生成器")
    print("="*80)
    
    generator = StaticGoalGenerator(goal_id=3, num_goals=12, n_agent=3)
    
    obs = [np.random.randn(10) for _ in range(3)]
    valid = [True, False, True]
    prev_goals = [0, 1, 2]
    
    new_goals = generator.generate(obs, valid, prev_goals)
    
    print(f"   输入: prev_goals={prev_goals}, valid={valid}")
    print(f"   输出: new_goals={new_goals}")
    
    assert new_goals == [3, 3, 3], f"应该全部是3，实际是{new_goals}"
    print("   ✓ 静态Goal生成器正确")
    return True


def test_random_generator():
    """测试随机Goal生成器"""
    print("\n" + "="*80)
    print("测试2: 随机Goal生成器")
    print("="*80)
    
    generator = RandomGoalGenerator(num_goals=12, n_agent=3)
    
    obs = [np.random.randn(10) for _ in range(3)]
    valid = [True, False, True]
    prev_goals = [0, 1, 2]
    
    new_goals = generator.generate(obs, valid, prev_goals)
    
    print(f"   输入: prev_goals={prev_goals}, valid={valid}")
    print(f"   输出: new_goals={new_goals}")
    
    # 检查valid=False的agent保持原goal
    assert new_goals[1] == prev_goals[1], f"valid=False时应保持原goal"
    # 检查valid=True的agent可能改变goal
    assert 0 <= new_goals[0] < 12, f"Goal应在[0, 12)范围内"
    assert 0 <= new_goals[2] < 12, f"Goal应在[0, 12)范围内"
    
    print("   ✓ 随机Goal生成器正确")
    return True


def test_round_robin_generator():
    """测试轮询Goal生成器"""
    print("\n" + "="*80)
    print("测试3: 轮询Goal生成器")
    print("="*80)
    
    generator = RoundRobinGoalGenerator(num_goals=12, n_agent=3)
    
    obs = [np.random.randn(10) for _ in range(3)]
    valid = [True, False, True]
    prev_goals = [0, 5, 11]
    
    new_goals = generator.generate(obs, valid, prev_goals)
    
    print(f"   输入: prev_goals={prev_goals}, valid={valid}")
    print(f"   输出: new_goals={new_goals}")
    
    # 检查valid=True的agent递增goal
    assert new_goals[0] == 1, f"应该从0递增到1，实际是{new_goals[0]}"
    assert new_goals[1] == 5, f"valid=False应保持5，实际是{new_goals[1]}"
    assert new_goals[2] == 0, f"应该从11循环到0，实际是{new_goals[2]}"
    
    print("   ✓ 轮询Goal生成器正确")
    return True


def test_observation_based_generator():
    """测试基于观察的Goal生成器"""
    print("\n" + "="*80)
    print("测试4: 基于观察的Goal生成器")
    print("="*80)
    
    generator = ObservationBasedGoalGenerator(num_goals=12, n_agent=3)
    
    obs = [np.random.randn(10) for _ in range(3)]
    valid = [True, False, True]
    prev_goals = [0, 1, 2]
    
    new_goals = generator.generate(obs, valid, prev_goals)
    
    print(f"   输入: prev_goals={prev_goals}, valid={valid}")
    print(f"   输出: new_goals={new_goals}")
    
    # 检查valid=False的agent保持原goal
    assert new_goals[1] == prev_goals[1], f"valid=False时应保持原goal"
    # 检查valid=True的agent生成了有效goal
    assert 0 <= new_goals[0] < 12, f"Goal应在[0, 12)范围内"
    assert 0 <= new_goals[2] < 12, f"Goal应在[0, 12)范围内"
    
    print("   ✓ 基于观察的Goal生成器正确")
    return True


def test_factory_function():
    """测试工厂函数"""
    print("\n" + "="*80)
    print("测试5: 工厂函数")
    print("="*80)
    
    # 测试创建不同类型的生成器
    generators = {
        "static": StaticGoalGenerator,
        "random": RandomGoalGenerator,
        "round_robin": RoundRobinGoalGenerator,
        "observation": ObservationBasedGoalGenerator,
    }
    
    for gen_type, expected_class in generators.items():
        gen = create_goal_generator(gen_type, num_goals=12, n_agent=3)
        assert isinstance(gen, expected_class), f"{gen_type}应该创建{expected_class.__name__}"
        print(f"   ✓ {gen_type} -> {expected_class.__name__}")
    
    # 测试无效类型
    try:
        create_goal_generator("invalid_type")
        assert False, "应该抛出ValueError"
    except ValueError as e:
        print(f"   ✓ 无效类型正确抛出异常: {e}")
    
    print("   ✓ 工厂函数正确")
    return True


def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("Goal Generator测试")
    print("="*80)
    
    results = []
    
    try:
        results.append(("StaticGenerator", test_static_generator()))
    except Exception as e:
        print(f"\n✗ StaticGenerator测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("StaticGenerator", False))
    
    try:
        results.append(("RandomGenerator", test_random_generator()))
    except Exception as e:
        print(f"\n✗ RandomGenerator测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("RandomGenerator", False))
    
    try:
        results.append(("RoundRobinGenerator", test_round_robin_generator()))
    except Exception as e:
        print(f"\n✗ RoundRobinGenerator测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("RoundRobinGenerator", False))
    
    try:
        results.append(("ObservationBasedGenerator", test_observation_based_generator()))
    except Exception as e:
        print(f"\n✗ ObservationBasedGenerator测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("ObservationBasedGenerator", False))
    
    try:
        results.append(("FactoryFunction", test_factory_function()))
    except Exception as e:
        print(f"\n✗ FactoryFunction测试失败: {e}")
        import traceback
        traceback.print_exc()
        results.append(("FactoryFunction", False))
    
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
