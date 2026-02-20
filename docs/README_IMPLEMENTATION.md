# PASS Framework 实施计划总结

## 文档导航

本目录包含PASS框架的完整实施计划，分为以下文档：

1. **IMPLEMENTATION_PLAN.md** - 总体规划和架构设计
2. **PHASE1_DETAILED_PLAN.md** - 阶段一：基础架构改造
3. **PHASE2_DETAILED_PLAN.md** - 阶段二：模拟LLM集成
4. **PHASE3_DETAILED_PLAN.md** - 阶段三：真实LLM接入

---

## 快速开始

### 前置条件
- Python 3.8+
- PyTorch 1.10+
- 已安装ACAC环境依赖
- （阶段三需要）OpenAI API Key

### 阶段一：开始实施

```bash
# 1. 创建pass_framework目录
cd /remote-home/share/dmb_nas/chenlingrui/MARL/MARL/PASS
mkdir -p pass_framework tests

# 2. 创建Goal空间模块
# 参考 PHASE1_DETAILED_PLAN.md 任务1

# 3. 修改ACAC网络
# 参考 PHASE1_DETAILED_PLAN.md 任务2

# 4. 运行第一个训练
python scripts/pass_main.py --env_name=ovcA7 --use_goal_conditioning=True
```

### 验证检查点

**阶段一完成标志**：
- [ ] Goal向量能传入网络
- [ ] 不同Goal下策略有差异
- [ ] 训练能正常收敛

**阶段二完成标志**：
- [ ] 触发器能检测性能停滞
- [ ] 价值屏蔽能过滤不合理Goal
- [ ] 完整闭环运行正常

**阶段三完成标志**：
- [ ] LLM能生成合理Goal
- [ ] 系统对LLM幻觉有鲁棒性
- [ ] 性能显著优于baseline

---

## 核心创新点总结

### 1. 物理异步，语义同步
- **问题**：LLM推理慢，RL执行快，且智能体异步
- **解决**：LLM低频触发，Goal异步注入，保持语义一致

### 2. 价值屏蔽机制
- **问题**：LLM可能产生幻觉，输出不合理Goal
- **解决**：Critic评估Goal价值，自动过滤低价值Goal

### 3. 反馈闭环
- **问题**：LLM不了解底层执行效果
- **解决**：Critic反馈给LLM，形成学习闭环

---

## 实施时间线

```
Week 1-2:  阶段一 - Goal-Conditioned ACAC
Week 3-4:  阶段二 - 模拟LLM + 价值屏蔽
Week 5-6:  阶段三 - 真实LLM接入
Week 7-8:  实验与论文撰写
```

---

## 关键技术决策

### 为什么用Goal而不是Reward？
- Goal更抽象，LLM更容易理解
- Goal不直接影响梯度，更鲁棒
- Goal可以通过Embedding学习物理含义

### 为什么需要价值屏蔽？
- LLM不了解环境物理约束
- 防止错误Goal破坏训练
- 提供底层对上层的"否决权"

### 为什么分三个阶段？
- 渐进式验证，降低风险
- 每个阶段都有独立价值
- 便于定位问题

---

## 常见问题

### Q1：如果阶段一训练不收敛怎么办？
A：
1. 先用固定Goal（如全部Explore）训练，验证基础架构
2. 检查Goal Embedding维度是否合适
3. 降低Goal Embedding学习率
4. 检查网络维度是否匹配

### Q2：价值屏蔽的阈值如何设置？
A：
1. 先运行原ACAC，记录正常训练时的Value范围
2. 设置阈值为正常Value的50%左右
3. 通过消融实验调整

### Q3：LLM成本太高怎么办？
A：
1. 增大触发间隔（min_interval）
2. 使用更便宜的模型（GPT-3.5）
3. 缓存相似状态的LLM输出
4. 阶段二的规则系统也能取得不错效果

### Q4：如何验证Goal确实起作用？
A：
1. 固定环境初始状态
2. 输入不同Goal
3. 观察动作分布的KL散度
4. 可视化不同Goal下的轨迹

---

## 实验建议

### 必做实验
1. **Baseline对比**：PASS vs 原ACAC
2. **消融实验**：
   - 无触发机制
   - 无价值屏蔽
   - 无反馈闭环
3. **鲁棒性测试**：注入错误Goal

### 可选实验
1. 不同LLM模型对比
2. 不同Goal空间设计
3. 不同触发策略
4. 多场景泛化（不同Overcooked地图）

---

## 论文撰写建议

### 核心贡献
1. 提出PASS框架，解决LLM-MARL异步协作问题
2. 设计价值屏蔽机制，提升系统鲁棒性
3. 实现语义-数值双向对齐

### 实验章节结构
1. 实验设置（环境、baseline、超参数）
2. 主实验结果（性能对比）
3. 消融实验（各模块贡献）
4. 鲁棒性分析（对LLM幻觉的抵抗力）
5. 案例分析（LLM推理示例）

### 可视化建议
1. 训练曲线对比图
2. Goal切换时间线
3. 价值屏蔽统计（接受率/拒绝率）
4. LLM推理示例（表格）
5. 不同Goal下的轨迹可视化

---

## 代码规范

### 命名约定
- 类名：大驼峰（GoalSpace）
- 函数名：小写下划线（generate_goals）
- 常量：大写下划线（GOAL_SPACE）

### 注释要求
- 每个类/函数都有docstring
- 关键逻辑有行内注释
- 修改原ACAC代码时标注修改点

### 测试要求
- 每个新模块都有单元测试
- 关键流程有集成测试
- 测试覆盖率 > 80%

---

## 资源链接

### 相关论文
- ACAC: Agent-Centric Actor-Critic
- M3HF: Multi-agent RL from Human Feedback
- DPT-Agent: Dual Process Theory Agent

### 代码参考
- ACAC原始代码：`acac/`
- Overcooked环境：`acac/env/`

### 工具
- Weights & Biases：训练可视化
- TensorBoard：本地可视化
- pytest：单元测试

---

## 联系与支持

如果在实施过程中遇到问题：
1. 查看对应阶段的详细文档
2. 检查验证点是否都通过
3. 查看常见问题部分
4. 记录问题和解决方案，更新文档

---

## 版本历史

- v1.0 (2025-12-15): 初始版本，完整三阶段计划

---

**祝实施顺利！期待你的PASS框架成功运行！**
