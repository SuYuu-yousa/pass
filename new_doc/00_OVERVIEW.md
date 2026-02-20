# PASS Framework 技术文档总览
# PASS Framework Technical Documentation Overview

## 文档结构 / Document Structure

本文档集详细描述了PASS (Physically Asynchronous, Semantically Synchronized) 框架的技术实现细节。

This documentation set provides detailed technical implementation of the PASS framework.

### 文档列表 / Document List

1. **00_OVERVIEW.md** (本文档) - 框架总览与架构设计
2. **01_LLM_MODULE.md** - 语义元控制器 (Semantic Meta-Controller)
3. **02_GOALTABLE_MODULE.md** - 目标空间与生成器 (Goal Space & Generator)
4. **03_ACTOR_MODULE.md** - 目标条件化Actor (Goal-Conditioned Actor)
5. **04_CRITIC_MODULE.md** - 语义感知Critic与价值屏蔽 (Semantic-Aware Critic & Value Shielding)
6. **05_INTEGRATION.md** - 系统集成与数据流 (System Integration & Data Flow)

---

## 1. PASS框架概述 / Framework Overview

### 1.1 核心思想 / Core Idea

PASS框架通过**双流架构**解决多智能体强化学习中的异步协作问题：

- **慢速语义流 (Slow Semantic Stream, SSS)**: LLM在高层进行战术规划
- **快速执行流 (Fast Execution Stream, FES)**: RL智能体在底层执行具体动作

The PASS framework addresses asynchronous cooperation in MARL through a **dual-stream architecture**:

- **Slow Semantic Stream (SSS)**: LLM performs high-level tactical planning
- **Fast Execution Stream (FES)**: RL agents execute specific actions at low level

### 1.2 系统架构图 / System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PASS Framework                                    │
│                  (Physically Asynchronous, Semantically Synchronized)      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    Slow Semantic Stream (SSS)                      │   │
│  │                         (Upper Layer)                              │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │                                                                     │   │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐         │   │
│  │  │   Trigger    │───▶│     LLM      │───▶│ Value Shield │         │   │
│  │  │  (Plateau    │    │ (Semantic    │    │  (Critic     │         │   │
│  │  │  Detection)  │    │ Controller)  │    │ Evaluation)  │         │   │
│  │  └──────────────┘    └──────────────┘    └──────┬───────┘         │   │
│  │         ▲                     │                         │           │   │
│  │         │                     ▼                         ▼           │   │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐         │   │
│  │  │  Performance │    │ Goal Vector  │    │   Feedback   │         │   │
│  │  │  Statistics  │    │ Generation   │    │    Loop      │         │   │
│  │  └──────────────┘    └──────────────┘    └──────────────┘         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                   │                                         │
│                                   ▼ (Goal Injection)                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    Fast Execution Stream (FES)                     │   │
│  │                         (Lower Layer)                              │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │                                                                     │   │
│  │  ┌──────────────────────────────────────────────────────────────┐  │   │
│  │  │              Goal-Conditioned ACAC                          │  │   │
│  │  ├──────────────────────────────────────────────────────────────┤  │   │
│  │  │                                                              │  │   │
│  │  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │  │   │
│  │  │  │   Actor 1   │  │   Actor 2   │  │   Actor N   │         │  │   │
│  │  │  │ π(a|s,h,g₁) │  │ π(a|s,h,g₂) │  │ π(a|s,h,gₙ) │         │  │   │
│  │  │  └─────┬───────┘  └─────┬───────┘  └─────┬───────┘         │  │   │
│  │  │        │                │                │                 │  │   │
│  │  │        └────────────────┼────────────────┘                 │  │   │
│  │  │                         │                                  │  │   │
│  │  │                         ▼                                  │  │   │
│  │  │                ┌─────────────────┐                        │  │   │
│  │  │                │ Aggregation     │                        │  │   │
│  │  │                │ Module          │                        │  │   │
│  │  │                └─────────┬───────┘                        │  │   │
│  │  │                          │                                │  │   │
│  │  │                          ▼                                │  │   │
│  │  │                ┌─────────────────┐                        │  │   │
│  │  │                │     Critic      │                        │  │   │
│  │  │                │  V(s,h,G_all)   │                        │  │   │
│  │  │                └─────────────────┘                        │  │   │
│  │  └──────────────────────────────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                   │                                         │
│                                   ▼                                         │
│                          ┌─────────────────┐                               │
│                          │   Environment   │                               │
│                          │   (Overcooked)  │                               │
│                          └─────────────────┘                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.3 关键设计原则 / Key Design Principles

#### 1.3.1 时间尺度分离 / Temporal Separation
- **慢流 (SSS)**: 秒级到分钟级，处理语义推理
- **快流 (FES)**: 毫秒级，处理动作执行

#### 1.3.2 异步解耦 / Asynchronous Decoupling
- **物理异步**: 智能体动作时长不同
- **语义同步**: 共享相同的战术目标

#### 1.3.3 双向反馈 / Bidirectional Feedback
- **上向下**: LLM指导RL策略
- **下向上**: Critic评估LLM指导质量

#### 1.3.4 鲁棒性保证 / Robustness Guarantee
- **价值屏蔽**: 过滤不合理Goal
- **默认后备**: LLM失败时的安全机制
- **渐进更新**: 避免突然的策略变化

---

## 2. 数学形式化 / Mathematical Formalization

### 2.1 问题定义 / Problem Definition

PASS框架将MARL建模为目标条件化的去中心化部分可观测马尔可夫决策过程：

**Goal-Conditioned Dec-POMDP**: 
$$\mathcal{M} = \langle \mathcal{N}, \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{P}, \mathcal{R}, \gamma, \mathcal{G} \rangle$$

其中：
- $\mathcal{N}$: 智能体集合
- $\mathcal{S}$: 状态空间
- $\mathcal{A}$: 动作空间
- $\mathcal{O}$: 观测空间
- $\mathcal{P}$: 状态转移概率
- $\mathcal{R}$: 奖励函数
- $\gamma$: 折扣因子
- $\mathcal{G}$: **语义目标空间** (新增)

### 2.2 目标条件化策略 / Goal-Conditioned Policy

传统ACAC策略：
$$\pi(a | s, h)$$

PASS框架策略：
$$\pi(a | s, h, g)$$

其中：
- $s$: 当前状态
- $h$: 历史编码
- $g$: 语义目标向量

### 2.3 语义感知价值函数 / Semantic-Aware Value Function

传统价值函数：
$$V(s, h)$$

PASS框架价值函数：
$$V(s, h, \mathcal{G})$$

其中 $\mathcal{G} = \{g_1, g_2, ..., g_N\}$ 是所有智能体的目标集合。

---

## 3. 核心模块概览 / Core Modules Overview

### 3.1 语义元控制器 (SMC) / Semantic Meta-Controller

**职责**: 高层战术规划

**输入**:
- 性能统计数据
- 环境状态快照
- 历史轨迹诊断

**输出**:
- 结构化语义目标 (JSON格式)

**关键机制**:
- 性能停滞检测触发器
- 无人值守上下文构建
- 结构化目标生成

详见: `01_LLM_MODULE.md`

### 3.2 目标空间与生成器 / Goal Space & Generator

**职责**: 定义和管理语义目标

**组件**:
- `GoalSpace`: 预定义目标集合
- `GoalEmbedding`: 可学习的目标嵌入层
- `GoalGenerator`: 多种目标生成策略

**目标空间示例**:
```python
goals = {
    "Idle": 0,
    "Get_Tomato": 1,
    "Get_Onion": 2,
    "Chop_Ingredient": 3,
    "Get_Plate": 4,
    "Assemble_Dish": 5,
    "Deliver_Dish": 6,
    "Assist_Chopping": 7,
    "Assist_Assembly": 8,
    "Coordinate_Delivery": 9,
    "Clear_Counter": 10,
    "Manage_Workspace": 11
}
```

详见: `02_GOALTABLE_MODULE.md`

### 3.3 目标条件化Actor / Goal-Conditioned Actor

**职责**: 执行具体动作

**架构**:
```
Input: [observation, history, goal_embedding]
  ↓
GRU Encoder (with goal conditioning)
  ↓
MLP Policy Head
  ↓
Output: Action Distribution
```

**关键特性**:
- 懒加载语义消费协议
- 异步目标更新
- 物理-语义混合状态编码

详见: `03_ACTOR_MODULE.md`

### 3.4 语义感知Critic / Semantic-Aware Critic

**职责**: 评估策略价值并屏蔽不合理目标

**架构**:
```
Input: [all_agent_states, all_goals]
  ↓
Semantic-Aware Aggregation
  ↓
Value Network
  ↓
Output: V(s, h, G)
```

**关键机制**:
- 价值屏蔽 (Value Shielding)
- Macro-GAE优势估计
- 语义反馈循环

详见: `04_CRITIC_MODULE.md`

---

## 4. 训练流程概览 / Training Workflow Overview

### 4.1 初始化阶段 / Initialization Phase

```
1. 初始化Actor网络 π_θ
2. 初始化Critic网络 V_ψ
3. 初始化目标嵌入表 E_goal
4. 设置默认目标 g_default = "Idle"
5. 初始化性能监控窗口
```

### 4.2 快速执行流 (FES) / Fast Execution Stream

```
Loop (每个时间步):
  For each agent i:
    1. 读取当前目标 g_i (懒加载)
    2. 编码输入: h_i = GRU([obs_i, time_i, g_i], h_i_prev)
    3. 采样动作: a_i ~ π(·|h_i)
    4. 执行动作并收集经验
    5. 当宏动作完成时，检查目标更新
  
  每 N 步:
    1. 计算Macro-GAE优势
    2. 更新Actor和Critic网络 (PPO)
```

### 4.3 慢速语义流 (SSS) / Slow Semantic Stream

```
When Triggered (性能停滞检测):
  1. 收集性能统计数据
  2. 构建LLM上下文Prompt
  3. LLM推理生成新目标
  4. 解析并验证目标
  5. 更新全局目标寄存器
  6. 等待智能体异步消费
```

### 4.4 价值屏蔽流程 / Value Shielding Flow

```
When New Goals Proposed:
  1. 计算 V(s_current, g_proposed)
  2. 比较 V(s_current, g_current)
  3. If V(g_proposed) < threshold:
       Reject and maintain g_current
     Else:
       Accept g_proposed
  4. 监控TD-Error异常
  5. 异常时触发LLM重新规划
```

---

## 5. 数据流图 / Data Flow Diagram

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ Environment │───▶│ Performance │───▶│   Trigger   │
│   States    │    │ Statistics  │    │ Detection   │
└─────────────┘    └─────────────┘    └──────┬──────┘
                                              │
                                              ▼ (When plateau detected)
                                    ┌─────────────┐
                                    │     LLM     │
                                    │ (Semantic   │
                                    │ Analysis)   │
                                    └──────┬──────┘
                                           │
                                           ▼ (Goal proposal)
                                    ┌─────────────┐
                                    │ Value Shield│
                                    │ (Critic     │
                                    │ Evaluation) │
                                    └──────┬──────┘
                                           │
                                           ▼ (Validated goals)
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Actor i   │◀───│ Goal Vector │◀───│ Goal Update │
│ π(a|s,h,gᵢ) │    │ Injection   │    │ Mechanism   │
└─────────────┘    └─────────────┘    └─────────────┘
       │
       ▼ (Actions)
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ Environment │───▶│   Rewards   │───▶│   Critic    │
│ Interaction │    │ & States    │    │  Training   │
└─────────────┘    └─────────────┘    └─────────────┘
                                              │
                                              ▼ (Value feedback)
                                    ┌─────────────┐
                                    │  Feedback   │
                                    │    Loop     │
                                    └─────────────┘
```

---

## 6. 技术创新点 / Technical Innovations

### 6.1 懒加载语义消费 / Lazy Semantic Consuming

**问题**: 传统方法强制所有智能体同步更新目标，导致等待时间

**解决方案**: 
- 全局语义寄存器
- 事件触发更新
- 异步目标消费

**优势**:
- 零等待时间
- 保持系统FPS
- 自然处理异步执行

### 6.2 价值屏蔽机制 / Value Shielding Mechanism

**问题**: LLM可能产生幻觉，生成不合理目标

**解决方案**:
- Critic作为目标鉴别器
- 基于价值函数的软屏蔽
- TD-Error异常检测

**优势**:
- 自动过滤错误目标
- 不会导致系统崩溃
- 提供反馈信号给LLM

### 6.3 可学习目标嵌入 / Learnable Goal Embedding

**问题**: 预训练语义可能与环境不对齐

**解决方案**:
- 可学习的查找表
- 端到端训练
- 梯度自动调整

**优势**:
- 解决Grounding问题
- 自适应环境特性
- 无需人工对齐

---

## 7. 实现状态 / Implementation Status

### 7.1 已实现模块 / Implemented Modules

✅ **Goal Space Definition** (`pass_framework/goal_space.py`)
- 12个预定义语义目标
- 可学习的嵌入层
- 索引映射机制

✅ **Goal Generator** (`pass_framework/goal_generator.py`)
- 静态生成器
- 随机生成器
- 轮询生成器
- 基于观测的生成器

✅ **ACAC Base Architecture** (`acac/acac_marl/cores/acac/`)
- Agent-Centric编码器
- GRU Actor网络
- 聚合模块
- Macro-GAE

### 7.2 待实现模块 / To Be Implemented

⚠️ **LLM Integration**
- 触发机制
- Prompt构建
- 输出解析
- API调用

⚠️ **Goal-Conditioned Networks**
- Actor网络修改
- Critic网络修改
- 目标嵌入集成

⚠️ **Value Shielding**
- 屏蔽逻辑
- TD-Error监控
- 反馈循环

### 7.3 测试状态 / Testing Status

✅ **单元测试**
- Goal Space测试
- Goal Generator测试
- 基础集成测试

⚠️ **集成测试**
- 端到端训练
- 性能对比
- 消融实验

---

## 8. 使用指南 / Usage Guide

### 8.1 快速开始 / Quick Start

```bash
# 1. 安装依赖
cd PASS
pip install -e .

# 2. 运行基础ACAC训练
python scripts/acac_main.py

# 3. 运行PASS训练 (待实现)
python scripts/pass_main.py
```

### 8.2 配置文件 / Configuration

主要配置文件位于 `scripts/params/`:
- `default.json`: 默认参数
- `alg/`: 算法参数
- `env/`: 环境参数

### 8.3 日志与可视化 / Logging & Visualization

```bash
# 查看训练日志
tail -f logs/pass_training.log

# 绘制训练曲线
python scripts/plot_loss_curves.py

# 性能对比
python scripts/compare_training.py
```

---

## 9. 性能指标 / Performance Metrics

### 9.1 训练效率 / Training Efficiency

- **LLM调用频率**: < 1% 训练步数
- **FPS影响**: < 5% 性能下降
- **内存开销**: +200MB (目标嵌入)

### 9.2 任务性能 / Task Performance

目标指标 (Overcooked环境):
- 训练效率提升: > 20%
- 最终性能提升: > 15%
- Goal接受率: > 80%
- 系统稳定性: 无崩溃运行

### 9.3 可解释性 / Interpretability

- LLM推理可读性
- 目标切换可追踪
- 价值屏蔽可审计

---

## 10. 参考文献 / References

### 10.1 核心论文 / Core Papers

1. **ACAC**: Agent-Centric Actor-Critic for Asynchronous Multi-Agent Reinforcement Learning
2. **M3HF**: Multi-agent Reinforcement Learning from Multi-phase Human Feedback of Mixed Quality
3. **DPT-Agent**: Dynamic Prompt Tuning for Multi-Agent Reinforcement Learning

### 10.2 相关工作 / Related Work

- Hierarchical Reinforcement Learning
- Goal-Conditioned RL
- Language-Conditioned RL
- Multi-Agent Communication

---

## 11. 常见问题 / FAQ

### Q1: 为什么不让LLM直接输出动作？

**A**: 
1. LLM推理延迟高，无法满足实时控制
2. 动作空间数值化，LLM不擅长精确控制
3. 缺乏环境反馈，无法在线学习

### Q2: 如何处理LLM幻觉？

**A**:
1. 价值屏蔽机制自动过滤
2. TD-Error监控异常检测
3. 反馈循环触发重新规划

### Q3: 目标空间如何设计？

**A**:
1. 基于任务分析预定义
2. 保持高层抽象
3. 避免过于具体的动作
4. 可通过消融实验验证

### Q4: 如何平衡LLM和RL的作用？

**A**:
1. LLM负责"做什么" (What)
2. RL负责"怎么做" (How)
3. 通过触发机制控制介入频率
4. 通过价值屏蔽保证安全性

---

## 12. 下一步计划 / Next Steps

### 短期 (1-2周) / Short-term

1. 完成LLM模块集成
2. 实现目标条件化网络
3. 基础端到端测试

### 中期 (1个月) / Mid-term

1. 实现价值屏蔽机制
2. 完整训练流程验证
3. 性能对比实验

### 长期 (2-3个月) / Long-term

1. 多场景泛化测试
2. 消融实验分析
3. 论文撰写

---

## 附录 / Appendix

### A. 术语表 / Glossary

- **SSS**: Slow Semantic Stream (慢速语义流)
- **FES**: Fast Execution Stream (快速执行流)
- **SMC**: Semantic Meta-Controller (语义元控制器)
- **GCAE**: Goal-Conditioned Asynchronous Executive (目标条件化异步执行器)
- **Macro-GAE**: Macro-level Generalized Advantage Estimation
- **Dec-POMDP**: Decentralized Partially Observable Markov Decision Process

### B. 代码结构 / Code Structure

```
PASS/
├── pass_framework/          # PASS核心模块
│   ├── __init__.py
│   ├── goal_space.py       # 目标空间定义
│   ├── goal_generator.py   # 目标生成器
│   └── llm_controller.py   # LLM控制器 (待实现)
├── acac/                    # ACAC基础架构
│   └── acac_marl/
│       ├── algs/           # 算法实现
│       └── cores/          # 核心组件
├── scripts/                 # 训练脚本
│   ├── acac_main.py        # ACAC训练
│   ├── pass_main.py        # PASS训练 (待实现)
│   └── params/             # 参数配置
├── tests/                   # 测试文件
├── docs/                    # 文档
└── new_doc/                 # 技术文档 (本文档集)
```

### C. 联系方式 / Contact

如有问题或建议，请参考项目README或提交Issue。

---

**文档版本**: v1.0  
**最后更新**: 2025-12-28  
**作者**: PASS Framework Team
