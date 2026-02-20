# LLM模块：语义元控制器 (Semantic Meta-Controller)
# LLM Module: Semantic Meta-Controller (SMC)

## 1. 模块概述 / Module Overview

语义元控制器(SMC)是PASS框架的"大脑"，负责高层战术规划。它通过稀疏介入机制，在RL智能体陷入困境时提供语义指导。

The Semantic Meta-Controller (SMC) is the "brain" of PASS framework, responsible for high-level tactical planning through sparse intervention when RL agents encounter difficulties.

### 1.1 设计哲学 / Design Philosophy

```
传统方法 (Traditional):
LLM → 每步调用 → 高延迟 → 训练慢
      ↓
    不可行

PASS方法 (PASS):
LLM → 性能停滞时调用 → 低频介入 → 高效
      ↓
    可行且高效
```

---

## 2. 触发机制：性能停滞检测 / Trigger Mechanism

### 2.1 数学定义 / Mathematical Definition

设 $J_k$ 为第 $k$ 个Episode的团队累积奖励：

$$J_k = \sum_{t=0}^{T_k} \sum_{i=1}^{N} r_i^t$$

其中：
- $T_k$: Episode $k$ 的长度
- $N$: 智能体数量
- $r_i^t$: 智能体 $i$ 在时间步 $t$ 的奖励

### 2.2 性能增益计算 / Performance Gain Calculation

计算滑动窗口内的平均性能增益：

$$\Delta \bar{J}_k = \frac{1}{W} \sum_{j=0}^{W-1} (J_{k-j} - J_{k-j-1})$$

其中：
- $W$: 窗口大小 (建议: 10-20 episodes)
- $\Delta \bar{J}_k$: 第 $k$ 个episode时的平均增益

**物理意义**: 
- $\Delta \bar{J}_k > 0$: 性能持续提升，RL自主学习有效
- $\Delta \bar{J}_k \approx 0$: 性能停滞，可能陷入局部最优
- $\Delta \bar{J}_k < 0$: 性能下降，策略崩溃

### 2.3 触发条件 / Trigger Condition

LLM介入条件：

$$\text{Trigger} = \begin{cases}
\text{True}, & \text{if } \Delta \bar{J}_k < \epsilon \text{ and } k \mod K_{min} = 0 \\
\text{False}, & \text{otherwise}
\end{cases}$$

参数说明：
- $\epsilon$: 停滞阈值 (建议: 0.01-0.05)
- $K_{min}$: 最小间隔保护 (建议: 50-100 episodes)

### 2.4 触发流程图 / Trigger Flow

```
开始新Episode k
    ↓
计算 J_k
    ↓
更新滑动窗口 [J_{k-W+1}, ..., J_k]
    ↓
计算 ΔJ̄_k
    ↓
ΔJ̄_k < ε ?  ──No──→ 继续RL训练
    ↓ Yes
k mod K_min = 0 ?  ──No──→ 继续RL训练
    ↓ Yes
触发LLM介入
    ↓
生成新Goal
    ↓
更新全局寄存器
    ↓
继续RL训练
```

---

## 3. 上下文构建 / Context Construction

### 3.1 输入结构 / Input Structure

LLM输入 $\mathcal{I}_{LLM}$ 包含三部分：

$$\mathcal{I}_{LLM} = \{\mathcal{I}_{static}, \mathcal{I}_{dynamic}, \mathcal{I}_{diagnosis}\}$$

### 3.2 静态任务描述 / Static Task Description

$\mathcal{I}_{static}$: 环境规则和目标空间定义

```
Task: Overcooked Cooperation
Agents: 2 chefs (Agent_0, Agent_1)
Objective: Prepare and deliver dishes to maximize score
Available Goals: {
  "Idle", "Get_Tomato", "Get_Onion", "Chop_Ingredient",
  "Get_Plate", "Assemble_Dish", "Deliver_Dish",
  "Assist_Chopping", "Assist_Assembly", "Coordinate_Delivery",
  "Clear_Counter", "Manage_Workspace"
}
```

### 3.3 动态状态快照 / Dynamic State Snapshot

$\mathcal{I}_{dynamic}$: 当前环境状态的文本化表示

**状态抽象函数**:

$$\mathcal{I}_{dynamic} = f_{abstract}(s_{global})$$

其中 $f_{abstract}$ 将网格状态转换为对象列表：

```python
def f_abstract(state):
    objects = []
    for pos, obj in state.grid:
        objects.append(f"{obj.type} at {pos}")
    
    agents = []
    for i, agent in enumerate(state.agents):
        agents.append(f"Agent_{i} at {agent.pos} holding {agent.held_object}")
    
    return {"objects": objects, "agents": agents}
```

**示例输出**:
```
Environment State:
- Objects: [Onion at (3,4), Pot_Empty at (5,5), Plate at (2,1)]
- Agents: [Agent_0 at (3,3) holding Tomato, Agent_1 at (5,4) holding None]
```

### 3.4 历史轨迹诊断 / Trajectory Diagnosis

$\mathcal{I}_{diagnosis}$: 最近窗口内的失败事件统计

**诊断指标**:

$$\mathcal{I}_{diagnosis} = \{N_{miss}, N_{collision}, T_{idle}, T_{blocked}\}$$

其中：
- $N_{miss}$: 错过订单数
- $N_{collision}$: 碰撞次数
- $T_{idle}$: 各智能体空闲时间占比
- $T_{blocked}$: 各智能体被阻塞时间占比

**计算公式**:

$$T_{idle}^i = \frac{\sum_{t} \mathbb{1}[a_i^t = \text{Idle}]}{T_{total}} \times 100\%$$

$$T_{blocked}^i = \frac{\sum_{t} \mathbb{1}[\text{collision\_detected}(s^t, i)]}{T_{total}} \times 100\%$$

**示例输出**:
```
Performance Diagnosis (Last 10 episodes):
- Missed Orders: 3 (2x Tomato Soup, 1x Onion Salad)
- Collisions: 15 times
- Idle Time: Agent_0 (40%), Agent_1 (10%)
- Blocked Time: Agent_0 (5%), Agent_1 (25%)
- Average Score: 45.2 (Previous: 44.8, Change: +0.9%)
```

### 3.5 完整Prompt模板 / Complete Prompt Template

```
System: You are a tactical coordinator for a multi-agent cooking team.
Analyze the current situation and assign optimal goals to each agent.

{I_static}

Current Situation:
{I_dynamic}

Recent Performance:
{I_diagnosis}

Task: Based on the bottleneck analysis, assign ONE goal from the available 
goal set to EACH agent. Output in JSON format:
{
  "Reasoning": "Brief analysis of the bottleneck",
  "Goals": {
    "Agent_0": "Goal_Name",
    "Agent_1": "Goal_Name"
  }
}
```

---

## 4. LLM推理与输出解析 / LLM Inference & Output Parsing

### 4.1 推理过程 / Inference Process

```
Prompt构建
    ↓
LLM API调用 (GPT-4/Claude/etc.)
    ↓
接收JSON响应
    ↓
验证格式
    ↓
解析Goal Token
    ↓
映射到Goal Index
```

### 4.2 输出格式 / Output Format

**标准输出**:
```json
{
  "Reasoning": "Agent_0 is idle while Agent_1 is overloaded with chopping. 
                The bottleneck is ingredient preparation.",
  "Goals": {
    "Agent_0": "Assist_Chopping",
    "Agent_1": "Chop_Ingredient"
  }
}
```

### 4.3 解析函数 / Parsing Function

**Goal Token到Index的映射**:

$$g_i^{token} \xrightarrow{f_{parse}} g_i^{index}$$

```python
def parse_llm_output(llm_response, goal_space):
    """
    解析LLM输出并转换为Goal索引
    
    Args:
        llm_response: LLM的JSON响应
        goal_space: GoalSpace对象
    
    Returns:
        goals: List[int], 每个智能体的Goal索引
    """
    try:
        data = json.loads(llm_response)
        goals = []
        
        for agent_id in sorted(data["Goals"].keys()):
            goal_name = data["Goals"][agent_id]
            goal_index = goal_space.get_goal_index(goal_name)
            goals.append(goal_index)
        
        return goals
    except Exception as e:
        # 失败时返回默认Goal
        return [0] * num_agents  # 0 = "Idle"
```

### 4.4 容错机制 / Error Handling

**多层后备策略**:

$$g_{final} = \begin{cases}
g_{LLM}, & \text{if parse success and valid} \\
g_{previous}, & \text{if parse failed} \\
g_{default}, & \text{if all failed}
\end{cases}$$

```
LLM输出
    ↓
JSON解析成功? ──No──→ 保持当前Goal
    ↓ Yes
Goal在空间内? ──No──→ 保持当前Goal
    ↓ Yes
通过价值屏蔽? ──No──→ 保持当前Goal
    ↓ Yes
更新Goal
```

---

## 5. 目标嵌入与注入 / Goal Embedding & Injection

### 5.1 可学习嵌入表 / Learnable Embedding Table

定义嵌入矩阵：

$$\mathbf{E}_{goal} \in \mathbb{R}^{|\mathcal{G}| \times d_{model}}$$

其中：
- $|\mathcal{G}|$: 目标空间大小 (例如: 12)
- $d_{model}$: 嵌入维度 (建议: 64-128)

**查找操作**:

$$\mathbf{g}_i = \mathbf{E}_{goal}[g_i^{index}] \in \mathbb{R}^{d_{model}}$$

**初始化策略**:

$$\mathbf{E}_{goal}[j] \sim \mathcal{N}(0, \frac{1}{\sqrt{d_{model}}})$$

### 5.2 嵌入更新 / Embedding Update

嵌入向量通过PPO的反向传播自动更新：

$$\mathbf{E}_{goal} \leftarrow \mathbf{E}_{goal} - \alpha \nabla_{\mathbf{E}_{goal}} \mathcal{L}_{PPO}$$

其中 $\mathcal{L}_{PPO}$ 是PPO损失函数（详见Actor模块文档）。

**物理意义**: 
- RL智能体通过梯度学习每个Goal Token的实际物理含义
- 解决了语言-物理的Grounding问题
- LLM负责"何时"给出信号，RL负责"如何"理解信号

### 5.3 异步注入协议 / Asynchronous Injection Protocol

**全局语义寄存器**:

$$\mathcal{G}_{register} = \{g_1, g_2, ..., g_N\} \text{ with version } v$$

**更新操作**:

$$\mathcal{G}_{register} \leftarrow \{g_1^{new}, g_2^{new}, ..., g_N^{new}\}, \quad v \leftarrow v + 1$$

**智能体读取**:

$$g_i^{local} \leftarrow \begin{cases}
\mathcal{G}_{register}[i], & \text{if } v_{local} < v_{register} \text{ and macro\_done} \\
g_i^{local}, & \text{otherwise}
\end{cases}$$

**时序图**:

```
时间轴 →

LLM:     |         触发         |                    |
         |          ↓           |                    |
         |    生成新Goal        |                    |
         |          ↓           |                    |
Register:|    更新 v=1          |                    |
         |                      |                    |
Agent_0: | 执行中... | 完成 → 读取v=1 | 执行新Goal... |
         |                      |                    |
Agent_1: | 执行中...........| 完成 → 读取v=1 | 执行新Goal |
         |                      |                    |
         t=0                  t=50                 t=100
```

---

## 6. 性能优化 / Performance Optimization

### 6.1 调用频率分析 / Call Frequency Analysis

**传统方法**:
- 每步调用: $N_{call} = T_{total}$
- 假设 $T_{total} = 1,000,000$ 步
- LLM调用次数: 1,000,000 次 ❌

**PASS方法**:
- 停滞触发: $N_{call} = \frac{T_{total}}{K_{min}} \times P_{plateau}$
- 假设 $K_{min} = 100$, $P_{plateau} = 0.1$
- LLM调用次数: $\frac{1,000,000}{100} \times 0.1 = 1,000$ 次 ✅

**效率提升**:

$$\text{Efficiency Gain} = \frac{N_{traditional}}{N_{PASS}} = \frac{1,000,000}{1,000} = 1000\times$$

### 6.2 延迟影响分析 / Latency Impact Analysis

**LLM推理延迟**: $\tau_{LLM} \approx 2-5$ 秒

**传统方法影响**:
- 每步等待: 总延迟 = $T_{total} \times \tau_{LLM}$
- 训练时间: $1,000,000 \times 3s = 34.7$ 天 ❌

**PASS方法影响**:
- 异步调用: 总延迟 = $N_{call} \times \tau_{LLM}$
- 额外时间: $1,000 \times 3s = 50$ 分钟 ✅

**FPS保持率**:

$$\text{FPS Retention} = \frac{\text{FPS}_{PASS}}{\text{FPS}_{baseline}} \approx 95\%$$

---

## 7. 实现伪代码 / Implementation Pseudocode

```python
class SemanticMetaController:
    def __init__(self, goal_space, window_size=10, epsilon=0.02, k_min=50):
        self.goal_space = goal_space
        self.window_size = window_size
        self.epsilon = epsilon
        self.k_min = k_min
        self.episode_rewards = []
        self.global_goal_register = [0] * num_agents  # 默认"Idle"
        self.version = 0
    
    def check_trigger(self, episode_idx, current_reward):
        """检查是否触发LLM介入"""
        self.episode_rewards.append(current_reward)
        
        # 不足窗口大小，不触发
        if len(self.episode_rewards) < self.window_size + 1:
            return False
        
        # 计算平均增益
        recent_rewards = self.episode_rewards[-self.window_size-1:]
        delta_J = np.mean([recent_rewards[i] - recent_rewards[i-1] 
                          for i in range(1, len(recent_rewards))])
        
        # 检查触发条件
        if delta_J < self.epsilon and episode_idx % self.k_min == 0:
            return True
        return False
    
    def construct_context(self, env_state, diagnosis):
        """构建LLM上下文"""
        prompt = f"""
System: You are a tactical coordinator for a multi-agent cooking team.

Available Goals: {list(self.goal_space.goals.keys())}

Current Situation:
{self._format_state(env_state)}

Recent Performance:
{self._format_diagnosis(diagnosis)}

Task: Assign ONE goal to EACH agent in JSON format.
"""
        return prompt
    
    def invoke_llm(self, prompt):
        """调用LLM API"""
        response = llm_api.generate(
            prompt=prompt,
            temperature=0.7,
            max_tokens=200
        )
        return response
    
    def parse_and_update(self, llm_response):
        """解析LLM输出并更新寄存器"""
        try:
            goals = self._parse_json(llm_response)
            self.global_goal_register = goals
            self.version += 1
            return True
        except Exception as e:
            print(f"Parse failed: {e}")
            return False
    
    def get_goal_for_agent(self, agent_id, macro_done, local_version):
        """智能体读取Goal（懒加载）"""
        if macro_done and local_version < self.version:
            return self.global_goal_register[agent_id], self.version
        else:
            return None, local_version  # 保持当前Goal
```

---

## 8. 实验配置建议 / Experimental Configuration

### 8.1 超参数设置 / Hyperparameter Settings

| 参数 | 符号 | 建议值 | 说明 |
|------|------|--------|------|
| 窗口大小 | $W$ | 10-20 | 太小不稳定，太大反应慢 |
| 停滞阈值 | $\epsilon$ | 0.01-0.05 | 根据奖励尺度调整 |
| 最小间隔 | $K_{min}$ | 50-100 | 避免频繁调用 |
| 嵌入维度 | $d_{model}$ | 64-128 | 平衡表达力和计算量 |
| LLM温度 | $T$ | 0.7-0.9 | 保持一定随机性 |

### 8.2 消融实验 / Ablation Studies

建议进行以下对比实验：

1. **无LLM基线**: 固定Goal = "Idle"
2. **随机Goal**: 随机选择Goal
3. **固定频率LLM**: 每 $K$ 个episode调用
4. **PASS完整**: 性能停滞触发

---

## 9. 常见问题 / FAQ

### Q1: 如何选择窗口大小 $W$？

**A**: 
- 奖励波动大 → 增大 $W$ (15-20)
- 奖励稳定 → 减小 $W$ (5-10)
- 通过验证集调优

### Q2: LLM输出不稳定怎么办？

**A**:
- 降低temperature (0.5-0.7)
- 增加few-shot示例
- 使用更强的模型 (GPT-4)
- 启用价值屏蔽机制

### Q3: 如何处理多智能体数量变化？

**A**:
- Prompt中动态生成智能体列表
- 解析时根据实际数量调整
- 寄存器大小自适应

---

**文档版本**: v1.0  
**最后更新**: 2025-12-28
