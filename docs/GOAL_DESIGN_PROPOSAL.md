# Goal 设计方案：从宏动作到语义目标

## 问题分析

### 当前 Goal 的问题
1. **粒度不匹配**：Goal 是任务级，宏动作是执行级
2. **缺少协作语义**：Overcooked 核心是协作，但 Goal 缺少协作模式
3. **与 LLM 指导脱节**：Goal 应该是战术级别，而非行为模式

### Overcooked 宏动作列表
```
执行级动作：
- stay, get_tomato, get_onion, get_plate, go_to_knife, 
  delivery, chop, go_to_counter, right, down, left, up
```

---

## 方案 A：任务导向 Goal（推荐）

### 设计理念
Goal 表示**当前应该完成的子任务**，一个 Goal 对应多个宏动作的组合。

### Goal 定义（Overcooked 场景）

```python
goals = {
    # 0. 基础行为
    "Idle": 0,                    # 等待/观察，对应 stay
    
    # 1. 食材准备阶段
    "Prepare_Tomato": 1,          # 获取并切番茄：get_tomato -> go_to_knife -> chop
    "Prepare_Onion": 2,           # 获取并切洋葱：get_onion -> go_to_knife -> chop
    "Prepare_Lettuce": 3,         # 获取并切生菜：get_lettuce -> go_to_knife -> chop
    
    # 2. 组装阶段
    "Assemble_Dish": 4,           # 组装菜品：get_plate -> 收集食材 -> go_to_counter
    
    # 3. 送餐阶段
    "Deliver_Dish": 5,            # 送餐：delivery
    
    # 4. 协作模式
    "Support_Chopping": 6,        # 支援切菜：帮队友拿食材到切菜台
    "Support_Assembly": 7,        # 支援组装：帮队友准备盘子/食材
    "Clear_Counter": 8,           # 清理台面：整理已切好的食材
}
```

### 优势
✅ **与宏动作对齐**：每个 Goal 对应明确的宏动作序列  
✅ **符合 Overcooked 流程**：准备 → 组装 → 送餐  
✅ **支持协作**：明确的支援类 Goal  
✅ **LLM 易理解**：Goal 名称语义清晰  

### Goal 到宏动作的映射示例
```python
goal_to_macro_actions = {
    "Prepare_Tomato": ["get_tomato", "go_to_knife", "chop"],
    "Prepare_Onion": ["get_onion", "go_to_knife", "chop"],
    "Assemble_Dish": ["get_plate", "get_chopped_tomato", "get_chopped_onion"],
    "Deliver_Dish": ["delivery"],
    "Support_Chopping": ["get_tomato", "go_to_knife"],  # 拿到切菜台但不切
}
```

---

## 方案 B：角色导向 Goal

### 设计理念
Goal 表示**智能体的角色分工**，更抽象，给 RL 更多自由度。

### Goal 定义

```python
goals = {
    "Idle": 0,                    # 待命
    "Ingredient_Specialist": 1,   # 食材专家：专注准备食材
    "Assembly_Specialist": 2,     # 组装专家：专注组装菜品
    "Delivery_Specialist": 3,     # 送餐专家：专注送餐
    "Flexible_Support": 4,        # 灵活支援：哪里需要去哪里
    "Resource_Manager": 5,        # 资源管理：管理盘子和台面
}
```

### 优势
✅ **更高层次抽象**：给 RL 更多探索空间  
✅ **适合长期协作**：角色分工更稳定  
✅ **减少 Goal 切换**：不需要频繁改变 Goal  

### 劣势
❌ **与宏动作映射模糊**：RL 需要更多训练才能理解  
❌ **LLM 指导困难**：角色概念比任务概念更抽象  

---

## 方案 C：混合 Goal（最灵活）

### 设计理念
结合任务和协作，分为**个体目标**和**团队目标**。

### Goal 定义

```python
goals = {
    # 个体任务目标（对应具体子任务）
    "Prepare_Ingredient": 0,      # 准备食材（通用）
    "Assemble_Dish": 1,           # 组装菜品
    "Deliver_Dish": 2,            # 送餐
    
    # 协作目标（对应团队配合）
    "Lead_Chopping": 3,           # 主导切菜流程
    "Lead_Assembly": 4,           # 主导组装流程
    "Assist_Partner": 5,          # 辅助队友（根据队友 Goal 调整）
    
    # 资源管理
    "Manage_Plates": 6,           # 管理盘子
    "Clear_Workspace": 7,         # 清理工作区
    
    # 特殊状态
    "Idle": 8,                    # 待命
}
```

### 优势
✅ **平衡任务和协作**：既有具体任务，又有协作模式  
✅ **适合 LLM 指导**：LLM 可以根据瓶颈分配 Goal  
✅ **支持动态调整**：可以在任务和协作间切换  

---

## 推荐方案：方案 A（任务导向）+ 扩展

### 最终推荐的 Goal 空间

```python
class GoalSpace:
    def __init__(self, goal_dim=64):
        self.goals = {
            # === 基础状态 ===
            "Idle": 0,                      # 待命/观察
            
            # === 食材准备（细粒度）===
            "Get_Tomato": 1,                # 获取番茄
            "Get_Onion": 2,                 # 获取洋葱
            "Chop_Ingredient": 3,           # 切食材（通用）
            
            # === 组装与送餐 ===
            "Get_Plate": 4,                 # 获取盘子
            "Assemble_Dish": 5,             # 组装菜品
            "Deliver_Dish": 6,              # 送餐
            
            # === 协作支援 ===
            "Assist_Chopping": 7,           # 支援切菜（拿食材到切菜台）
            "Assist_Assembly": 8,           # 支援组装（准备食材/盘子）
            "Coordinate_Delivery": 9,       # 协调送餐（避免冲突）
            
            # === 资源管理 ===
            "Clear_Counter": 10,            # 清理台面
            "Manage_Workspace": 11,         # 管理工作区
        }
```

### 为什么选择这个方案？

1. **与宏动作对齐**：
   - `Get_Tomato` → `get_tomato` 宏动作
   - `Chop_Ingredient` → `go_to_knife` + `chop` 宏动作
   - `Deliver_Dish` → `delivery` 宏动作

2. **支持 LLM 指导**：
   - LLM 可以说："当前瓶颈是番茄不够，Agent 0 设置为 Get_Tomato"
   - LLM 可以说："两个智能体都在切菜，Agent 1 改为 Assist_Assembly"

3. **支持协作**：
   - 明确的支援类 Goal（Assist_Chopping, Assist_Assembly）
   - 协调类 Goal（Coordinate_Delivery）

4. **适合价值屏蔽**：
   - 如果环境中没有番茄，`Get_Tomato` 的 V(s, g) 会很低
   - Critic 可以学习到"没有盘子时 Assemble_Dish 无意义"

---

## Goal 与宏动作的关系

### 关系类型

1. **一对一**：`Deliver_Dish` → `delivery`
2. **一对多**：`Chop_Ingredient` → `go_to_knife` + `chop`
3. **多对多**：`Assemble_Dish` → 多个 `get_*` 宏动作的组合

### 实现方式

Goal 不直接控制宏动作，而是通过 **Goal-Conditioned Policy** 影响宏动作选择：

```python
# Actor 网络
action_logits = actor(obs, goal_embedding)  # Goal 作为条件输入
macro_action = sample(action_logits)        # RL 自己学习 Goal → 宏动作的映射
```

这样的好处：
- RL 可以学习到**同一个 Goal 在不同情况下选择不同宏动作**
- 例如：`Chop_Ingredient` 在手里有番茄时 → `go_to_knife`，没有时 → `get_tomato`

---

## 与 PHASE1 的关系

### 当前实现（任务 1.1）
- ✅ 已实现 GoalSpace 和 GoalEmbedding 的基础架构
- ✅ 支持任意数量的 Goal
- ✅ 支持多智能体场景

### 需要修改的地方
只需修改 `goal_space.py` 中的 `goals` 字典：

```python
# 从
self.goals = {
    "Explore": 0,
    "Focus_Chopping": 1,
    ...
}

# 改为
self.goals = {
    "Idle": 0,
    "Get_Tomato": 1,
    "Get_Onion": 2,
    ...
}
```

**代码架构无需改动**，只需更新 Goal 定义！

---

## 实验验证建议

### 消融实验
1. **Goal 粒度对比**：
   - 粗粒度（6 个 Goal）vs 细粒度（12 个 Goal）
   - 观察训练速度和最终性能

2. **Goal 类型对比**：
   - 任务导向 vs 角色导向
   - 观察协作效率

3. **Goal 数量对比**：
   - 3/6/9/12 个 Goal
   - 找到最优平衡点

### 可视化分析
- 绘制 Goal 切换频率
- 分析不同 Goal 下的宏动作分布
- 验证 Goal 与任务阶段的对应关系

---

## 总结

**推荐使用方案 A（任务导向 Goal）**，因为：
1. ✅ 与 Overcooked 宏动作自然对齐
2. ✅ 支持 LLM 战术级指导
3. ✅ 明确的协作语义
4. ✅ 适合价值屏蔽机制
5. ✅ 代码改动最小（只需修改 Goal 定义）

这个设计既保持了语义的高层次抽象（适合 LLM），又与底层宏动作有清晰的对应关系（适合 RL 学习）。
