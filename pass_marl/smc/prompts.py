"""
Prompt templates for SMC LLM calls.

REASON_TEMPLATE: Initial goal generation from environment state.
REFINE_TEMPLATE: Goal refinement based on V-value feedback.

Output format is JSON with goals per agent and optional reward function code.
"""

REASON_TEMPLATE = """\
You are a high-level planner for a cooperative multi-agent Overcooked kitchen environment.

## Current State
{state_text}

## Available Goal Types
{goal_list}

## Task
Assign a goal to each of the {n_agent} agents to maximize task completion efficiency.
Consider:
- Current positions and holdings of each agent
- Which subtasks are in progress vs. needed
- Coordination: avoid assigning the same subtask to multiple agents
- Task pipeline: ingredients must be fetched → chopped → plated → delivered

## Output Format
Return a JSON object with exactly this structure:
{{
  "goals": {{
    "agent_0": "<GOAL_NAME>",
    "agent_1": "<GOAL_NAME>",
    "agent_2": "<GOAL_NAME>"
  }},
  "reward_function": "lambda obs, action, agent_id: <expression>",
  "reasoning": "<brief explanation>"
}}

The reward_function should be a Python lambda that takes (obs, action, agent_id) and returns a float.
obs is a 32-length numpy array. Use only basic math (sqrt, abs, min, max).
"""

REFINE_TEMPLATE = """\
You are refining goal assignments for a cooperative multi-agent Overcooked kitchen.

## Current State
{state_text}

## Previous Goal Assignment
{previous_goals}

## Value Assessment
The Critic network estimated these V-values for the previous goals:
{v_values}

Goals with low V-values indicate the Critic believes those assignments are suboptimal.

## Available Goal Types
{goal_list}

## Self-Reflection
- Which agents have low V-values and why?
- Are there coordination conflicts?
- Should any agent switch to a different subtask?

## Task
Provide improved goal assignments. Return JSON:
{{
  "goals": {{
    "agent_0": "<GOAL_NAME>",
    "agent_1": "<GOAL_NAME>",
    "agent_2": "<GOAL_NAME>"
  }},
  "reward_function": "lambda obs, action, agent_id: <expression>",
  "reasoning": "<brief explanation of changes>"
}}
"""
