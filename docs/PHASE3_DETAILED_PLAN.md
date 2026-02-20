# 阶段三：真实LLM接入（Real LLM Deployment）

## 目标
接入真实LLM（如GPT-4、Claude等），替换阶段二的规则系统，完成端到端PASS系统。

## 时间安排
- 第1-2天：LLM API集成
- 第3-4天：Prompt工程优化
- 第5-6天：输出解析与错误处理
- 第7天：完整系统测试

---

## 任务1：LLM API集成

### 1.1 创建LLM接口模块
**文件**：`pass_framework/llm_interface.py`

```python
import openai
import json
from typing import Dict, List

class LLMInterface:
    """LLM接口封装"""
    def __init__(self, model_name="gpt-4", api_key=None, temperature=0.7):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.temperature = temperature
        
        openai.api_key = self.api_key
    
    def query(self, prompt, max_tokens=500):
        """
        查询LLM
        
        Args:
            prompt: str, 输入提示
            max_tokens: int, 最大生成token数
        
        Returns:
            response: str, LLM输出
        """
        try:
            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert in multi-agent coordination."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM query error: {e}")
            return None
```

### 1.2 创建语义控制器
**文件**：`pass_framework/semantic_controller.py`

```python
from pass_framework.llm_interface import LLMInterface
from pass_framework.goal_space import GoalSpace

class SemanticMetaController:
    """语义元控制器（SMC）"""
    def __init__(self, goal_space, llm_interface):
        self.goal_space = goal_space
        self.llm = llm_interface
        self.prompt_template = self._load_prompt_template()
    
    def generate_goals(self, num_agents, stats, env_state, feedback=None):
        """
        使用LLM生成Goal
        
        Args:
            num_agents: int
            stats: dict, 性能统计
            env_state: dict, 环境状态
            feedback: dict, 上次反馈（可选）
        
        Returns:
            result: dict, 包含goals和reasoning
        """
        # 1. 构建Prompt
        prompt = self._build_prompt(num_agents, stats, env_state, feedback)
        
        # 2. 查询LLM
        llm_output = self.llm.query(prompt)
        
        if llm_output is None:
            # LLM失败，使用默认Goal
            return self._get_default_goals(num_agents)
        
        # 3. 解析输出
        parsed_result = self._parse_llm_output(llm_output, num_agents)
        
        return parsed_result
    
    def _build_prompt(self, num_agents, stats, env_state, feedback):
        """构建Prompt"""
        # 详见任务2
        pass
    
    def _parse_llm_output(self, llm_output, num_agents):
        """解析LLM输出"""
        # 详见任务3
        pass
    
    def _get_default_goals(self, num_agents):
        """默认Goal（LLM失败时使用）"""
        return {
            'goals': [0] * num_agents,  # Explore
            'reason': 'LLM failed, using default',
            'confidence': 0.0
        }
```

**验证点**：
- [ ] LLM API能正常调用
- [ ] 错误处理机制有效
- [ ] 默认Goal作为后备方案

---

## 任务2：Prompt工程优化

### 2.1 设计Prompt模板
**文件**：`pass_framework/prompts/goal_generation_prompt.txt`

```
You are an expert coordinator for a multi-agent cooking team in the Overcooked environment.

## Task Description
The agents need to cooperate to prepare and deliver dishes. Each agent can perform macro-actions like chopping, cooking, and delivering.

## Available Goals
You can assign the following goals to each agent:
- Explore: General exploration
- Focus_Chopping: Prioritize chopping ingredients
- Focus_Cooking: Prioritize cooking dishes
- Focus_Delivery: Prioritize delivering completed dishes
- Assist_Teammate: Help blocked teammates
- Wait: Wait for better timing

## Current Situation
Number of agents: {num_agents}

Performance Statistics:
- Mean reward (last 20 episodes): {mean_reward:.2f}
- Reward trend: {trend}
- Min/Max reward: {min_reward:.2f} / {max_reward:.2f}

Environment State:
- Chopped ingredients: {chopped_count}
- Cooked dishes: {cooked_count}
- Delivered dishes: {delivered_count}
- Agents holding: {agents_holding}

{feedback_section}

## Your Task
Analyze the bottleneck and assign ONE goal to EACH agent.

## Output Format (JSON)
{{
  "reasoning": "Brief analysis of the current bottleneck",
  "goals": {{
    "agent_0": "Focus_Chopping",
    "agent_1": "Focus_Cooking"
  }},
  "confidence": 0.8
}}

Respond ONLY with valid JSON.
```

### 2.2 Prompt构建函数
**文件**：`pass_framework/semantic_controller.py`（补充）

```python
def _build_prompt(self, num_agents, stats, env_state, feedback):
    """构建Prompt"""
    # 加载模板
    with open('pass_framework/prompts/goal_generation_prompt.txt', 'r') as f:
        template = f.read()
    
    # 填充变量
    feedback_section = ""
    if feedback:
        feedback_section = f"""
Previous Feedback:
- Value assessment: {feedback['value_assessment']}
- Recommendation: {feedback['recommendation']}
"""
    
    prompt = template.format(
        num_agents=num_agents,
        mean_reward=stats.get('mean_reward', 0),
        trend=stats.get('recent_trend', 'unknown'),
        min_reward=stats.get('min_reward', 0),
        max_reward=stats.get('max_reward', 0),
        chopped_count=env_state.get('chopped_onions', 0),
        cooked_count=env_state.get('cooked_dishes', 0),
        delivered_count=env_state.get('delivered_dishes', 0),
        agents_holding=env_state.get('agents_holding', []),
        feedback_section=feedback_section
    )
    
    return prompt
```

### 2.3 Few-shot示例（可选）
如果LLM输出不稳定，可以在Prompt中添加示例：

```
## Example 1
Input: Mean reward: -30, Chopped: 0, Cooked: 2
Output: {{"reasoning": "No ingredients prepared", "goals": {{"agent_0": "Focus_Chopping", "agent_1": "Focus_Cooking"}}}}

## Example 2
Input: Mean reward: 50, Chopped: 5, Cooked: 0
Output: {{"reasoning": "Too many ingredients, need cooking", "goals": {{"agent_0": "Focus_Cooking", "agent_1": "Focus_Delivery"}}}}
```

**验证点**：
- [ ] Prompt清晰明确
- [ ] LLM能理解任务
- [ ] 输出格式符合预期

---

## 任务3：输出解析与错误处理

### 3.1 输出解析器
**文件**：`pass_framework/semantic_controller.py`（补充）

```python
import re

def _parse_llm_output(self, llm_output, num_agents):
    """解析LLM输出"""
    try:
        # 1. 提取JSON（LLM可能输出额外文本）
        json_match = re.search(r'\{.*\}', llm_output, re.DOTALL)
        if not json_match:
            raise ValueError("No JSON found in LLM output")
        
        json_str = json_match.group(0)
        result = json.loads(json_str)
        
        # 2. 验证必需字段
        if 'goals' not in result:
            raise ValueError("Missing 'goals' field")
        
        # 3. 解析Goal
        goals_dict = result['goals']
        goals = []
        
        for i in range(num_agents):
            agent_key = f'agent_{i}'
            if agent_key not in goals_dict:
                # 缺失智能体，使用默认
                goals.append(0)
            else:
                goal_name = goals_dict[agent_key]
                goal_index = self.goal_space.get_goal_index(goal_name)
                
                if goal_index is None:
                    # 无效Goal名称，使用默认
                    print(f"Warning: Invalid goal '{goal_name}', using Explore")
                    goals.append(0)
                else:
                    goals.append(goal_index)
        
        # 4. 返回结果
        return {
            'goals': goals,
            'reason': result.get('reasoning', 'No reasoning provided'),
            'confidence': result.get('confidence', 0.5)
        }
    
    except Exception as e:
        print(f"Error parsing LLM output: {e}")
        print(f"Raw output: {llm_output}")
        return self._get_default_goals(num_agents)
```

### 3.2 鲁棒性增强
**策略1：重试机制**
```python
def generate_goals_with_retry(self, num_agents, stats, env_state, feedback=None, max_retries=3):
    """带重试的Goal生成"""
    for attempt in range(max_retries):
        result = self.generate_goals(num_agents, stats, env_state, feedback)
        
        # 检查结果有效性
        if result['confidence'] > 0.3:  # 置信度阈值
            return result
        
        print(f"Retry {attempt+1}/{max_retries} due to low confidence")
    
    # 所有重试失败，使用默认
    return self._get_default_goals(num_agents)
```

**策略2：输出验证**
```python
def _validate_goals(self, goals, num_agents):
    """验证Goal有效性"""
    if len(goals) != num_agents:
        return False
    
    for goal in goals:
        if goal < 0 or goal >= self.goal_space.num_goals:
            return False
    
    return True
```

**验证点**：
- [ ] 能正确解析标准JSON输出
- [ ] 能处理格式错误的输出
- [ ] 重试机制有效
- [ ] 默认Goal作为最终后备

---

## 任务4：完整系统集成

### 4.1 更新训练脚本
**文件**：`scripts/pass_main.py`（最终版）

```python
from pass_framework.llm_interface import LLMInterface
from pass_framework.semantic_controller import SemanticMetaController

def main(args):
    # 初始化LLM
    llm = LLMInterface(
        model_name=args.llm_model,
        api_key=args.llm_api_key,
        temperature=args.llm_temperature
    )
    
    # 初始化语义控制器
    smc = SemanticMetaController(
        goal_space=goal_space,
        llm_interface=llm
    )
    
    # 替换阶段二的规则生成器
    # goal_generator = IntelligentMockGoalGenerator(...)  # 阶段二
    goal_generator = smc  # 阶段三
    
    # 其余流程保持不变
    for episode in range(args.num_episodes):
        ...
        if trigger.should_trigger():
            # 使用LLM生成Goal
            goal_proposal = goal_generator.generate_goals_with_retry(
                num_agents=env.n_agents,
                stats=stats,
                env_state=env_state,
                feedback=feedback
            )
            
            # 价值屏蔽评估
            is_valid, value, feedback_msg = value_shield.evaluate_goals(...)
            
            if is_valid:
                alg.update_goals(goal_proposal['goals'])
                logger.info(f"LLM reasoning: {goal_proposal['reason']}")
            else:
                logger.warning(f"LLM goal rejected: {feedback_msg}")
```

### 4.2 配置参数
**文件**：`scripts/params/pass_params.py`（补充）

```python
def get_pass_params(args):
    params = get_env_params(args)
    
    params.update({
        # LLM相关
        'llm_model': 'gpt-4',
        'llm_api_key': None,  # 从环境变量读取
        'llm_temperature': 0.7,
        'llm_max_tokens': 500,
        'llm_max_retries': 3,
        
        # 其他参数保持不变
        ...
    })
    
    return params
```

**验证点**：
- [ ] LLM能正常集成到训练循环
- [ ] API调用成功
- [ ] 系统端到端运行无错误

---

## 任务5：实验验证

### 5.1 对比实验
**实验组**：
1. Baseline: 原ACAC
2. PASS-Mock: 阶段二的规则系统
3. PASS-LLM: 阶段三的真实LLM

**评估指标**：
- 训练效率（达到目标性能的步数）
- 最终性能（平均回报）
- Goal质量（多样性、合理性）
- 鲁棒性（对LLM幻觉的抵抗力）

### 5.2 消融实验
**实验1：不同LLM模型**
- GPT-4 vs GPT-3.5 vs Claude

**实验2：Prompt变体**
- 有/无Few-shot示例
- 有/无反馈信息

**实验3：价值屏蔽阈值**
- threshold = [-5, -10, -15]

### 5.3 鲁棒性测试
**测试1：注入错误Goal**
手动让LLM输出不合理Goal，验证价值屏蔽是否有效。

**测试2：LLM不可用**
模拟API失败，验证系统是否能降级到默认Goal。

**验证点**：
- [ ] PASS-LLM性能优于Baseline
- [ ] LLM输出Goal合理且多样
- [ ] 系统对LLM错误有鲁棒性
- [ ] 价值屏蔽有效过滤幻觉

---

## 任务6：优化与调优

### 6.1 Prompt优化
根据实验结果迭代Prompt：
- 调整描述清晰度
- 添加/删除示例
- 调整输出格式要求

### 6.2 超参数调优
- LLM temperature
- 触发频率
- 价值屏蔽阈值

### 6.3 成本优化
- 使用更便宜的模型（如GPT-3.5）
- 减少触发频率
- 缓存相似状态的LLM输出

**验证点**：
- [ ] Prompt经过至少3轮迭代
- [ ] 超参数调优完成
- [ ] 成本在可接受范围

---

## 阶段三交付清单

### 新增代码文件
- [x] `pass_framework/llm_interface.py`
- [x] `pass_framework/semantic_controller.py`
- [x] `pass_framework/prompts/goal_generation_prompt.txt`
- [x] `scripts/pass_main.py`（LLM版本）

### 实验结果
- [x] 对比实验报告
- [x] 消融实验结果
- [x] 鲁棒性测试报告
- [x] 可视化图表

### 文档
- [x] API使用说明
- [x] Prompt设计文档
- [x] 完整系统文档

### 验证标准
- [x] 端到端系统运行成功
- [x] 性能显著优于Baseline
- [x] 鲁棒性测试通过
- [x] 论文实验数据完整

---

## 最终系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                     PASS Framework                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐         ┌──────────────┐                │
│  │   LLM API    │────────▶│     SMC      │                │
│  │  (GPT-4)     │         │ (Semantic    │                │
│  └──────────────┘         │  Controller) │                │
│                           └──────┬───────┘                │
│                                  │                         │
│                                  ▼                         │
│                           ┌──────────────┐                │
│                           │   Trigger    │                │
│                           │  (Plateau    │                │
│                           │  Detection)  │                │
│                           └──────┬───────┘                │
│                                  │                         │
│                                  ▼                         │
│                           ┌──────────────┐                │
│                           │ Value Shield │                │
│                           │  (Critic     │                │
│                           │  Evaluation) │                │
│                           └──────┬───────┘                │
│                                  │                         │
│                                  ▼                         │
│  ┌────────────────────────────────────────────────┐      │
│  │         Goal-Conditioned ACAC                  │      │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐    │      │
│  │  │ Actor 1  │  │ Actor 2  │  │ Actor N  │    │      │
│  │  └────┬─────┘  └────┬─────┘  └────┬─────┘    │      │
│  │       │             │             │           │      │
│  │       └─────────────┴─────────────┘           │      │
│  │                     │                         │      │
│  │                     ▼                         │      │
│  │              ┌──────────────┐                 │      │
│  │              │    Critic    │                 │      │
│  │              │  (Aggregated)│                 │      │
│  │              └──────────────┘                 │      │
│  └────────────────────────────────────────────────┘      │
│                                                           │
│                     ▼                                     │
│              ┌──────────────┐                            │
│              │  Environment │                            │
│              │  (Overcooked)│                            │
│              └──────────────┘                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 论文实验建议

### 主实验
1. **性能对比**：PASS vs ACAC vs M3HF vs DPT-Agent
2. **训练效率**：收敛速度对比
3. **Goal质量**：LLM生成Goal的合理性分析

### 消融实验
1. 无触发机制（固定频率）
2. 无价值屏蔽（盲目接受LLM）
3. 无反馈闭环（单向指导）

### 可视化
1. 训练曲线
2. Goal切换时间线
3. 价值屏蔽统计
4. LLM推理示例

---

## 完成标志
- [ ] 所有三个阶段完成
- [ ] 所有测试通过
- [ ] 实验数据完整
- [ ] 论文初稿完成

**恭喜！PASS框架实施完成！**
