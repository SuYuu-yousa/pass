# PASS Framework Implementation Plan
## Physically Asynchronous, Semantically Synchronized Multi-Agent RL

---

## 文档说明
本文档是PASS框架的完整实施计划，包含详细的代码模块设计、实施步骤和验证方法。
文档分为三个主要阶段，每个阶段都有明确的目标、可交付成果和验证标准。

---

## 核心思想总结

**问题定位**：
1. LLM提供语义理解优势，但存在推理慢、可能产生幻觉的问题
2. 底层RL（ACAC）提供异步执行能力和鲁棒性，但缺乏高层语义指导
3. 固定宏动作集限制了智能体的适应能力

**解决方案**：
- 上层：LLM作为语义元控制器（SMC），低频触发，输出Goal向量
- 下层：目标条件化异步执行器（GCAE），基于ACAC改造，接收Goal并执行
- 闭环：Critic价值屏蔽机制，过滤LLM幻觉，反馈调整

---

## 三阶段实施路线

### 阶段一：基础架构改造（Goal-Conditioned ACAC）
**目标**：在ACAC基础上实现目标条件化，使用模拟Goal输入进行训练
**时长**：2-3周
**核心产出**：
- 可接收Goal向量的Actor-Critic网络
- 异步Goal接收机制
- 基础训练流程验证

### 阶段二：模拟LLM集成（Mock LLM Integration）
**目标**：用规则系统模拟LLM输出，验证整体框架流程
**时长**：2-3周
**核心产出**：
- 性能停滞检测触发器
- 规则化Goal生成器
- 价值屏蔽机制
- 完整训练-指导闭环

### 阶段三：真实LLM接入（Real LLM Deployment）
**目标**：接入真实LLM，完成端到端系统
**时长**：1-2周
**核心产出**：
- LLM API集成
- Prompt工程优化
- 完整PASS系统
- 实验对比验证

---

## 代码架构设计

### 目录结构
```
PASS/
├── acac/                          # 原ACAC代码
│   ├── acac_marl/
│   │   ├── cores/
│   │   │   └── acac/
│   │   │       ├── models.py      # [修改] Actor-Critic网络
│   │   │       ├── acac.py        # [修改] 主算法
│   │   │       └── buffer.py      # [修改] 经验回放
│   │   └── misc/
│   └── env/
├── pass_framework/                # [新增] PASS框架核心
│   ├── __init__.py
│   ├── goal_space.py             # Goal空间定义
│   ├── semantic_controller.py    # 语义元控制器
│   ├── trigger.py                # 触发机制
│   ├── value_shield.py           # 价值屏蔽
│   └── llm_interface.py          # LLM接口（阶段三）
├── scripts/
│   ├── pass_main.py              # [新增] PASS训练主脚本
│   └── params/
│       └── pass_params.py        # [新增] PASS参数配置
└── tests/                         # [新增] 单元测试
    ├── test_goal_conditioning.py
    ├── test_trigger.py
    └── test_value_shield.py
```

---

## 关键技术点

### 1. Goal空间设计
```python
# 预定义语义目标空间
GOAL_SPACE = {
    "Explore": 0,
    "Focus_Chopping": 1,
    "Focus_Cooking": 2,
    "Focus_Delivery": 3,
    "Assist_Teammate": 4,
    "Wait": 5
}
```

### 2. 网络架构修改
- Actor输入：`[observation, history_encoding, goal_embedding]`
- Critic输入：`[global_state, all_agent_goals]`
- Goal Embedding：可学习的查找表

### 3. 异步Goal更新协议
- 全局Goal寄存器：存储每个智能体的当前Goal
- 懒加载机制：智能体仅在宏动作结束时读取新Goal
- 版本控制：避免重复读取

### 4. 价值屏蔽机制
- 基于Macro-GAE计算优势函数
- 低价值Goal自动被PPO抑制
- TD-Error监控触发LLM重规划

---

## 实施原则

1. **渐进式开发**：每个阶段都有独立的验证点
2. **向后兼容**：保留原ACAC代码，通过配置开关切换
3. **模块化设计**：各组件独立可测试
4. **充分验证**：每个模块都有单元测试和集成测试
5. **文档同步**：代码和文档同步更新

---

## 验证标准

### 阶段一验证
- [ ] Goal向量能正确传入网络
- [ ] 不同Goal下策略有明显差异
- [ ] 训练收敛速度不低于原ACAC

### 阶段二验证
- [ ] 触发器能正确检测性能停滞
- [ ] 规则系统能生成合理Goal
- [ ] 价值屏蔽能过滤不合理Goal
- [ ] 整体性能优于原ACAC

### 阶段三验证
- [ ] LLM能理解环境状态
- [ ] LLM输出Goal合理且多样
- [ ] 系统对LLM幻觉有鲁棒性
- [ ] 最终性能显著优于baseline

---

## 风险与应对

### 风险1：Goal空间设计不合理
**应对**：阶段一进行充分的消融实验，调整Goal粒度

### 风险2：价值屏蔽效果不明显
**应对**：阶段二通过注入错误Goal测试屏蔽效果

### 风险3：LLM输出不稳定
**应对**：阶段三设计鲁棒的Prompt和输出解析

### 风险4：训练时间过长
**应对**：使用GPU并行，优化触发频率

---

## 下一步行动

请确认以上整体规划是否符合预期。确认后，我将为你生成：
1. 阶段一详细实施文档（包含具体代码修改点）
2. 每个模块的代码模板
3. 测试用例设计

**请回复确认或提出修改意见。**
