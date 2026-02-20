# PASS Framework 评估标准与性能基准

## 量化成功标准

### 阶段一：Goal-Conditioned ACAC
**基准**: 原始ACAC性能
**目标**:
- 训练收敛速度: 不低于baseline的90%
- 最终性能: 不低于baseline的95%
- Goal影响度: 不同Goal下策略KL散度 > 0.1
- 内存开销: 增加 < 20%

**具体指标**:
```
Environment: Overcooked-A (ovcA7)
Baseline ACAC: 平均回报 ~45 (1000 episodes)
Goal-Conditioned ACAC: 平均回报 > 42.75
训练时间: < 110% of baseline
```

### 阶段二：模拟LLM集成
**基准**: 阶段一Goal-Conditioned ACAC
**目标**:
- 性能提升: > 10%
- 触发精度: 真正停滞时触发率 > 80%
- 价值屏蔽效果: 错误Goal拒绝率 > 70%
- 系统稳定性: 连续运行1000 episodes无崩溃

**具体指标**:
```
Environment: Overcooked-A (ovcA7)
PASS-Mock: 平均回报 > 47 (相比baseline +4.4%)
Goal更新频率: 每50-100 episodes触发一次
价值屏蔽准确率: > 75%
```

### 阶段三：真实LLM接入
**基准**: 阶段二模拟系统
**目标**:
- 性能提升: > 15% (相比原ACAC)
- Goal质量: LLM生成Goal的合理性评分 > 4.0/5.0
- 鲁棒性: 注入10%错误Goal时性能下降 < 5%
- 成本效率: LLM调用次数 < 总训练步数的1%

**具体指标**:
```
Environment: Overcooked-A (ovcA7)
PASS-LLM: 平均回报 > 51.75 (相比baseline +15%)
LLM调用成本: < $10 per 1000 episodes
Goal多样性: 使用所有6种Goal类型
系统响应时间: Goal更新延迟 < 5秒
```

## 对比实验设计

### 主实验：性能对比
**实验组**:
1. **Baseline**: 原始ACAC
2. **PASS-Fixed**: Goal-Conditioned ACAC + 固定Goal轮换
3. **PASS-Rule**: Goal-Conditioned ACAC + 规则触发
4. **PASS-LLM**: 完整PASS框架

**环境设置**:
- Overcooked-A, B, C (3个地图)
- 每个设置运行5个随机种子
- 训练1000 episodes
- 评估最后100 episodes的平均性能

**预期结果**:
```
Baseline:     45 ± 3
PASS-Fixed:   47 ± 3  (+4.4%)
PASS-Rule:    49 ± 3  (+8.9%)
PASS-LLM:     52 ± 3  (+15.6%)
```

### 消融实验：模块贡献
**实验组**:
1. **No-Trigger**: 固定频率Goal更新
2. **No-Shield**: 无价值屏蔽，盲目接受LLM Goal
3. **No-Feedback**: 无反馈闭环，LLM不知道执行效果
4. **Full-PASS**: 完整框架

**评估维度**:
- 训练效率 (收敛速度)
- 最终性能 (平均回报)
- 系统稳定性 (方差)
- Goal质量 (合理性评分)

### 鲁棒性测试：抗干扰能力
**测试1: LLM幻觉注入**
```python
# 人工注入错误Goal
error_goals = ["NonExistentGoal", "ImpossibleTask", "ConflictingObjective"]
# 测试系统是否能自动过滤
expected_rejection_rate = 90%
```

**测试2: 网络延迟模拟**
```python
# 模拟LLM API延迟
api_delays = [1s, 5s, 10s, timeout]
# 测试系统降级机制
expected_fallback_success_rate = 95%
```

**测试3: 部分智能体失效**
```python
# 模拟智能体故障
failure_scenarios = ["agent_freeze", "random_actions", "communication_loss"]
# 测试系统适应能力
expected_performance_retention = 80%
```

## 评估指标体系

### 1. 性能指标 (Performance Metrics)
```python
# 主要指标
mean_episode_reward = np.mean(episode_rewards[-100:])
convergence_speed = episodes_to_reach_threshold(threshold=0.8 * target_performance)
sample_efficiency = total_env_steps / final_performance

# 次要指标
reward_variance = np.var(episode_rewards[-100:])
success_rate = np.mean(episode_successes[-100:])
```

### 2. Goal质量指标 (Goal Quality Metrics)
```python
# Goal多样性
goal_diversity = len(set(generated_goals)) / total_goals
goal_distribution_entropy = -sum(p * log(p) for p in goal_probabilities)

# Goal合理性 (人工评分)
goal_reasonableness_score = expert_evaluation(goals, contexts)  # 1-5分

# Goal有效性
goal_effectiveness = correlation(goal_changes, performance_improvements)
```

### 3. 系统指标 (System Metrics)
```python
# 触发精度
trigger_precision = true_plateaus_detected / total_triggers
trigger_recall = true_plateaus_detected / total_plateaus

# 价值屏蔽效果
shield_accuracy = (correct_accepts + correct_rejects) / total_evaluations
false_positive_rate = incorrect_rejects / total_rejects

# 系统稳定性
crash_rate = system_crashes / total_episodes
memory_usage = max_memory_consumption / baseline_memory
```

### 4. 成本指标 (Cost Metrics)
```python
# 计算成本
llm_api_calls = total_llm_queries
llm_cost = api_calls * cost_per_call
training_time = total_wall_clock_time

# 效率指标
cost_per_performance_unit = llm_cost / performance_improvement
time_per_episode = training_time / total_episodes
```

## 统计显著性要求

### 实验设计原则
- **多种子**: 每个实验至少5个随机种子
- **足够样本**: 每个设置至少1000 episodes
- **统计检验**: 使用t-test或Mann-Whitney U test
- **显著性水平**: p < 0.05
- **效应量**: Cohen's d > 0.5 (中等效应)

### 结果报告格式
```python
# 示例结果报告
results = {
    "PASS-LLM": {
        "mean": 52.3,
        "std": 2.8,
        "ci_95": (49.5, 55.1),
        "p_value": 0.003,  # vs baseline
        "effect_size": 0.72,
        "improvement": "+15.6%"
    }
}
```

## 可视化要求

### 1. 训练曲线图
```python
# 必需图表
- 平均回报 vs Episodes (所有方法对比)
- 收敛速度对比 (达到80%性能的步数)
- 方差分析 (error bars或confidence intervals)
```

### 2. Goal分析图
```python
# Goal相关可视化
- Goal使用频率分布图
- Goal切换时间线
- Goal-性能相关性热力图
- 不同Goal下的轨迹可视化
```

### 3. 系统监控图
```python
# 系统性能监控
- 触发器激活时间点
- 价值屏蔽决策统计
- LLM响应时间分布
- 内存和计算资源使用
```

## 基准数据集

### 环境配置
```python
environments = {
    "Overcooked-A": {"layout": "cramped_room", "horizon": 400},
    "Overcooked-B": {"layout": "asymmetric_advantages", "horizon": 400},
    "Overcooked-C": {"layout": "coordination_ring", "horizon": 400},
    "Overcooked-Random": {"layout": "random_layout", "horizon": 400}
}
```

### 超参数设置
```python
hyperparameters = {
    "learning_rate": 3e-4,
    "batch_size": 256,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_ratio": 0.2,
    "goal_dim": 64,
    "trigger_window": 20,
    "trigger_threshold": 0.01,
    "value_shield_threshold": -10.0
}
```

## 成功里程碑

### 阶段一里程碑
- [ ] Goal向量能正确传入网络 (技术验证)
- [ ] 不同Goal下策略有显著差异 (KL散度 > 0.1)
- [ ] 训练收敛且性能不低于baseline 95%
- [ ] 所有单元测试通过

### 阶段二里程碑
- [ ] 触发器能准确检测性能停滞 (精度 > 80%)
- [ ] 价值屏蔽能有效过滤错误Goal (准确率 > 75%)
- [ ] 完整闭环运行稳定 (1000 episodes无崩溃)
- [ ] 性能提升 > 10% (相比阶段一)

### 阶段三里程碑
- [ ] LLM能生成合理且多样的Goal (评分 > 4.0/5.0)
- [ ] 系统对LLM幻觉有鲁棒性 (错误Goal拒绝率 > 90%)
- [ ] 最终性能显著优于baseline (提升 > 15%, p < 0.05)
- [ ] 成本控制在合理范围 (< $10 per 1000 episodes)

## 论文实验章节结构

### 4.1 实验设置
- 环境描述
- 基准方法
- 超参数配置
- 评估协议

### 4.2 主实验结果
- 性能对比表格
- 训练曲线图
- 统计显著性分析

### 4.3 消融实验
- 各模块贡献分析
- 超参数敏感性分析
- 设计选择验证

### 4.4 鲁棒性分析
- 抗干扰能力测试
- 泛化能力验证
- 失效模式分析

### 4.5 案例研究
- LLM推理示例
- Goal切换可视化
- 协作行为分析

### 4.6 计算成本分析
- 训练时间对比
- 内存使用分析
- LLM调用成本

## 质量保证检查清单

### 实验可重现性
- [ ] 代码开源且文档完整
- [ ] 随机种子固定
- [ ] 环境版本锁定
- [ ] 超参数完整记录

### 数据完整性
- [ ] 所有实验数据保存
- [ ] 日志文件完整
- [ ] 中间结果可追溯
- [ ] 异常情况记录

### 结果可信度
- [ ] 多次独立运行
- [ ] 统计检验通过
- [ ] 效应量足够大
- [ ] 结果符合预期

### 报告规范性
- [ ] 图表清晰美观
- [ ] 数据表格完整
- [ ] 统计信息准确
- [ ] 结论有数据支撑
