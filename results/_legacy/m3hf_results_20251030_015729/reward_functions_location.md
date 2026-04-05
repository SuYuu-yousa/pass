# 奖励函数存储位置说明

## 当前状态

根据代码分析，**奖励函数在当前实现中主要存储在内存中**，具体位置如下：

### 1. 内存存储（运行时）

奖励函数存储在 `agents_reward_data` 字典中，包含以下字段：

```python
agents_reward_data = {
    f"agent_{i}": {
        "reward_function_pool": [],      # 奖励函数（lambda函数对象）
        "reward_function_strings": [],  # 奖励函数的字符串表示 ⭐
        "reward_function_explanation": [], # 奖励函数的解释说明
        "feedback_json": [],             # 原始反馈JSON
        "assignment_feedback": [],       # 分配给agent的原始反馈文本
        "weights_pool": []               # 权重值
    }
}
```

**关键位置：** `m3hf.py` 第1152行、1167行
- 当 `Aggregation=True` 时，使用 `reward_aggregation()` 生成
- 当 `Aggregation=False` 时，使用 `single_reward_function()` 生成

### 2. 文件存储（当前限制）

**⚠️ 重要发现：奖励函数的字符串表示目前没有被保存到文件中！**

代码中只在 `DEBUG=True` 时保存 `generation_{N}_data.json`，但该文件只包含：
- performance
- feedback_history
- feedback_quality_scores
- agents_data（仅包含 num_functions 和 weights）

**缺少的内容：**
- ❌ `reward_function_strings` - 奖励函数的代码字符串
- ❌ `reward_function_explanation` - 函数解释
- ❌ `assignment_feedback` - 原始反馈文本

### 3. 代码中的保存逻辑

**位置：** `m3hf.py` 第1404-1430行

```python
# Save generation data for analysis (optional)
generation_data = {
    'generation': generation,
    'performance': this_generation_final_return_mean,
    'feedback_history': feedback_history[-1:],
    'feedback_quality_scores': feedback_quality_scores,
    'agents_data': {
        agent_id: {
            'num_functions': len(agents_reward_data[agent_id]["reward_function_pool"]),
            'weights': agents_reward_data[agent_id]["weights_pool"],
            'learning_rates': agents_reward_data[agent_id].get("learning_rates", [])
        }
        for agent_id in agents_reward_data
    }
}

# 只在 DEBUG 模式下保存
if DEBUG:
    # 保存到 generation_{N}/generation_{N}_data.json
    # ⚠️ 注意：没有保存 reward_function_strings！
```

### 4. 临时输出（DEBUG模式）

**位置：** `m3hf.py` 第1276-1278行

```python
if DEBUG:
    for i in range(num_agents):
        print(agents_reward_data[f"agent_{i}"]["reward_function_strings"][-1])
```

这只会**打印到控制台**，不会保存到文件。

## 如何获取奖励函数？

### 方法1：修改代码保存奖励函数（推荐）

修改 `m3hf.py` 中的保存逻辑，在 `generation_data` 中添加奖励函数信息：

```python
generation_data = {
    'generation': generation,
    'performance': this_generation_final_return_mean,
    'feedback_history': feedback_history[-1:],
    'feedback_quality_scores': feedback_quality_scores,
    'agents_data': {
        agent_id: {
            'num_functions': len(agents_reward_data[agent_id]["reward_function_pool"]),
            'weights': agents_reward_data[agent_id]["weights_pool"],
            'learning_rates': agents_reward_data[agent_id].get("learning_rates", []),
            # 添加以下内容：
            'reward_function_strings': agents_reward_data[agent_id]["reward_function_strings"],
            'reward_function_explanation': agents_reward_data[agent_id]["reward_function_explanation"],
            'assignment_feedback': agents_reward_data[agent_id]["assignment_feedback"]
        }
        for agent_id in agents_reward_data
    }
}
```

### 方法2：从训练日志中提取

如果训练时启用了日志，可以尝试从以下位置查找：
- 控制台输出（如果重定向到文件）
- WandB日志（如果启用了 `use_wandb=True`）
- Ray日志文件

### 方法3：重新运行并保存

在训练代码中添加保存逻辑，确保奖励函数被保存到文件。

## 建议的改进方案

1. **立即保存奖励函数字符串**
   - 修改 `generation_data` 字典，包含 `reward_function_strings`
   - 确保每次generation结束时都保存

2. **创建独立的奖励函数文件**
   - 为每个generation创建 `reward_functions.json`
   - 包含所有agent的完整奖励函数信息

3. **保存可读性更好的格式**
   - 同时保存字符串和解释
   - 便于后续分析和理解

## 当前可用的数据

虽然奖励函数字符串没有保存，但可以从以下文件获取相关信息：

1. **`generation_{N}_data.json`**
   - 包含权重信息
   - 可以推断哪些函数被使用

2. **`feedback_summary.md`**（已创建）
   - 包含所有generation的反馈内容
   - 反馈是生成奖励函数的基础

3. **训练日志**
   - 可能包含DEBUG模式下的打印输出

---

*分析时间：2025-01-30*  
*代码位置：`m3hf.py` 第1012-1430行*































