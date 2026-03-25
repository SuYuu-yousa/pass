"""
LLMClient: OpenAI API compatible LLM call wrapper for SMC.

Handles reason/refine calls, JSON parsing, and fallback on parse failure.
Supports mock_mode for testing the full Agentic Loop without a real LLM.
"""

import json
import logging
import re
from typing import Dict, List, Optional

from pass_marl.smc.prompts import REASON_TEMPLATE, REFINE_TEMPLATE

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM API client for SMC reason/refine calls.

    When mock_mode=True, reason() and refine() return deterministic
    task-aware JSON responses without calling any external API.
    This allows verifying the full Agentic Loop pipeline
    (Perceive -> Reason -> Verify -> Refine) end-to-end.
    """

    _INGREDIENT_GOAL = {
        "lettuce": "FETCH_LETTUCE",
        "onion": "FETCH_ONION",
        "tomato": "FETCH_TOMATO",
    }

    def __init__(self, api_base="https://api.openai.com/v1",
                 model_name="gpt-4", api_key=None,
                 temperature=0.7, max_tokens=512,
                 mock_mode=False, task_name=""):
        self.api_base = api_base
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.mock_mode = mock_mode
        self.task_name = task_name
        self._client = None

        # Parse task ingredients for mock responses
        self._task_ingredients = []
        if task_name:
            for ing in ("lettuce", "onion", "tomato"):
                if ing in task_name.lower():
                    self._task_ingredients.append(ing)

    def _get_client(self):
        """Lazy-init OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    base_url=self.api_base,
                    api_key=self.api_key or "dummy",
                )
            except ImportError:
                logger.error("openai package not installed. "
                             "Install with: pip install openai")
                raise
        return self._client

    def _call_llm(self, messages: list) -> Optional[str]:
        """Make a chat completion call, return content string or None."""
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return None

    def _parse_response(self, raw: Optional[str]) -> Optional[Dict]:
        """Parse LLM response string into a dict."""
        if raw is None:
            return None
        text = raw.strip()
        m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if m:
            text = m.group(1).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM JSON: %s", text[:120])
            return None

    # ------------------------------------------------------------------ #
    #  Mock LLM responses (for pipeline verification)                     #
    # ------------------------------------------------------------------ #

    def _mock_reason(self, n_agent: int) -> Dict:
        """Generate a deterministic mock Reason response.

        Assigns FETCH goals for task ingredients round-robin across agents,
        remaining agents get FOCUS_CHOP or FOCUS_PLATE.
        """
        goals = {}
        fetch_goals = [self._INGREDIENT_GOAL[ing]
                       for ing in self._task_ingredients]
        fallback_goals = ["FOCUS_CHOP", "FOCUS_PLATE", "FOCUS_DELIVER"]

        for i in range(n_agent):
            if i < len(fetch_goals):
                goals[f"agent_{i}"] = fetch_goals[i]
            else:
                goals[f"agent_{i}"] = fallback_goals[i % len(fallback_goals)]

        return {
            "goals": goals,
            "reward_function": "lambda obs, action, agent_id: 0.02 if action != 0 else -0.01",
            "reasoning": f"[mock] Initial assignment for '{self.task_name}': "
                         f"fetch ingredients then process.",
        }

    def _mock_refine(self, previous_goals: Dict, v_values: Dict,
                     n_agent: int) -> Dict:
        """Generate a deterministic mock Refine response.

        Simulates the Verify->Refine loop: finds the agent with the lowest
        V-value and switches its goal to a different one that no other agent
        is already assigned to (avoids coordination conflicts).
        """
        goals = dict(previous_goals)

        # Find agent with lowest V-value
        worst_agent = min(v_values, key=lambda k: v_values[k])
        current_goal = goals.get(worst_agent, "NONE")

        # Goals already taken by other agents
        taken = {g for a, g in goals.items() if a != worst_agent}

        # Candidate pool: task-relevant fetch goals + process goals
        fetch_goals = [self._INGREDIENT_GOAL[ing]
                       for ing in self._task_ingredients]
        candidates = fetch_goals + ["FOCUS_CHOP", "FOCUS_PLATE",
                                    "FOCUS_DELIVER", "COORDINATE_CHOP",
                                    "COORDINATE_PLATE"]

        # Pick first candidate that differs from current AND isn't taken
        new_goal = current_goal
        for g in candidates:
            if g != current_goal and g not in taken:
                new_goal = g
                break
        goals[worst_agent] = new_goal

        return {
            "goals": goals,
            "reward_function": "lambda obs, action, agent_id: 0.02 if action != 0 else -0.01",
            "reasoning": f"[mock] Refined: switched {worst_agent} from "
                         f"{current_goal} to {new_goal} (lowest V-value).",
        }

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def reason(self, state_text: str, available_goals: List[str],
               n_agent: int) -> Optional[Dict]:
        """Reason phase: generate candidate goals and reward function."""
        if self.mock_mode:
            return self._mock_reason(n_agent)

        goal_list = "\n".join(f"- {g}" for g in available_goals)
        prompt = REASON_TEMPLATE.format(
            state_text=state_text, goal_list=goal_list, n_agent=n_agent)
        raw = self._call_llm([{"role": "user", "content": prompt}])
        return self._parse_response(raw)

    def refine(self, state_text: str, previous_goals: Dict,
               v_values: Dict, available_goals: List[str],
               n_agent: int) -> Optional[Dict]:
        """Refine phase: improve goals based on V-value feedback."""
        if self.mock_mode:
            return self._mock_refine(previous_goals, v_values, n_agent)

        goal_list = "\n".join(f"- {g}" for g in available_goals)
        prompt = REFINE_TEMPLATE.format(
            state_text=state_text,
            previous_goals=json.dumps(previous_goals, indent=2),
            v_values=json.dumps(v_values, indent=2),
            goal_list=goal_list, n_agent=n_agent)
        raw = self._call_llm([{"role": "user", "content": prompt}])
        return self._parse_response(raw)
