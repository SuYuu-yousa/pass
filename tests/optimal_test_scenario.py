#!/usr/bin/env python3
"""
最优测试场景配置
预期PASS相对ACAC提升：15-25%
"""

OPTIMAL_TEST_CONFIG = {
    'env_name': 'ovcA7',  # Overcooked-A，协作需求最高
    'horizon': 400,       # 足够长的episode
    'sparse_reward': True, # 只有交付时给奖励
    'num_episodes': 500,   # 快速看到趋势
    'eval_interval': 50,   # 频繁评估
    
    # PASS特定配置
    'goal_switch_interval': 100,  # 每100步可能切换Goal
    'trigger_threshold': 0.01,    # 敏感的停滞检测
    'value_shield_threshold': -15.0,  # 适中的屏蔽阈值
}

# 预期结果对比
EXPECTED_RESULTS = {
    'ACAC_baseline': {
        'final_reward': 45,
        'convergence_episodes': 400,
        'success_rate': 0.6
    },
    'PASS_expected': {
        'final_reward': 52,  # +15.6%提升
        'convergence_episodes': 300,  # 更快收敛
        'success_rate': 0.75  # 更高成功率
    }
}

def run_optimal_test():
    """运行最优测试场景"""
    print("推荐测试场景：")
    print(f"环境: {OPTIMAL_TEST_CONFIG['env_name']}")
    print(f"预期提升: {EXPECTED_RESULTS['PASS_expected']['final_reward'] - EXPECTED_RESULTS['ACAC_baseline']['final_reward']} 分")
    print(f"预期提升率: {((EXPECTED_RESULTS['PASS_expected']['final_reward'] / EXPECTED_RESULTS['ACAC_baseline']['final_reward']) - 1) * 100:.1f}%")

if __name__ == "__main__":
    run_optimal_test()
