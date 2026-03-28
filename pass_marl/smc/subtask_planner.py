"""
SubtaskPlanner: 为每个 agent 生成有序的 subtask 序列。

subtask_id 直接对应 Overcooked macro action index。
planner 不区分地图类型——它根据 n_action 判断是否有 go_to_counter，
根据 env_state 中 agent 的位置判断谁在上半区/下半区。

这模拟了 LLM 的推理过程：看到状态描述 → 推理出合理分配。
未来替换为真正的 LLM 时，只需要替换 plan() 的实现。

Macro actions:
  0: stay, 1: get_tomato, 2: get_lettuce, 3: get_onion,
  4: get_plate_1, 5: get_plate_2, 6: go_to_knife_1, 7: go_to_knife_2,
  8: deliver, 9: chop
  Map A: 10-13: right/down/left/up (n_action=14)
  Map B/C: 10: go_to_counter, 11-14: right/down/left/up (n_action=15)
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

INGREDIENT_ACTION = {"lettuce": 2, "tomato": 1, "onion": 3}
KNIFE_ACTIONS = [6, 7]
CHOP_ACTION = 9
PLATE_ACTIONS = [4, 5]
DELIVER_ACTION = 8
STAY_ACTION = 0
GO_TO_COUNTER = 10


class SubtaskPlanner:
    """Rule-based subtask planner that simulates LLM reasoning.

    Looks at task ingredients, agent count, and whether counter-passing
    is available (n_action >= 15) to produce coordinated subtask sequences.
    """

    def __init__(self, task_name: str = "", n_action: int = 14):
        self.task_name = task_name.lower()
        self.n_action = n_action
        self.has_counter = n_action >= 15
        self.ingredients = self._parse_ingredients(self.task_name)

    @staticmethod
    def _parse_ingredients(task_name: str) -> List[str]:
        ingredients = []
        for ing in ("lettuce", "onion", "tomato"):
            if ing in task_name:
                ingredients.append(ing)
        return ingredients if ingredients else ["lettuce", "onion", "tomato"]

    def plan(self, env_state: Optional[Dict], n_agent: int
             ) -> Dict[int, List[int]]:
        """Generate subtask sequences for all agents.

        Reasoning (simulating what an LLM would do):
        1. Parse what ingredients are needed
        2. Check if map has counter (split layout) or not
        3. If counter: assign fetcher(s) in lower half, processor(s) in upper
        4. If no counter: each agent handles one ingredient end-to-end
        5. Always include plate + deliver at the end
        """
        if self.has_counter and n_agent >= 2:
            return self._plan_with_counter(env_state, n_agent)
        return self._plan_direct(env_state, n_agent)

    def _plan_direct(self, env_state: Optional[Dict], n_agent: int
                     ) -> Dict[int, List[int]]:
        """Direct plan: each agent handles ingredient(s) end-to-end.

        Used for Map A where all agents can reach everything.
        Full pipeline: fetch → knife → chop → (plate → deliver for last agent)
        """
        plans = {}
        for i in range(n_agent):
            if i < len(self.ingredients):
                ing = self.ingredients[i]
                fetch = INGREDIENT_ACTION[ing]
                knife = KNIFE_ACTIONS[i % len(KNIFE_ACTIONS)]
                seq = [fetch, knife, CHOP_ACTION]
                # Last ingredient handler also plates and delivers
                if i == len(self.ingredients) - 1 or i == n_agent - 1:
                    seq.extend([PLATE_ACTIONS[0], DELIVER_ACTION])
                plans[i] = seq
            else:
                plans[i] = [PLATE_ACTIONS[i % len(PLATE_ACTIONS)],
                            DELIVER_ACTION]
        return plans

    def _plan_with_counter(self, env_state: Optional[Dict], n_agent: int
                           ) -> Dict[int, List[int]]:
        """Counter plan: split roles into fetcher(s) and processor(s).

        Looks at env_state to determine which agents are in the lower half
        (near ingredients → fetcher) vs upper half (near knives → processor).
        This simulates LLM seeing agent positions and reasoning about roles.
        """
        plans = {}

        # Determine which agents are in lower half (fetcher) vs upper half (processor)
        # Map B/C: y=3 is the central wall, y<3 = upper, y>3 = lower
        mid_y = 3
        fetchers = []
        processors = []

        if env_state and 'agents' in env_state:
            for aid, agent_info in enumerate(env_state['agents']):
                if agent_info['y'] > mid_y:
                    fetchers.append(aid)
                else:
                    processors.append(aid)
        else:
            # Fallback: default layout (agent 1 lower, 0/2 upper)
            fetchers = [1]
            processors = [0, 2] if n_agent >= 3 else [0]

        # Ensure at least 1 fetcher and 1 processor
        if not fetchers and processors:
            fetchers.append(processors.pop())
        if not processors and fetchers:
            processors.append(fetchers.pop())

        # Fetchers: get ingredients → pass via counter
        for fid in fetchers:
            seq = []
            for ing in self.ingredients:
                seq.append(INGREDIENT_ACTION[ing])
                seq.append(GO_TO_COUNTER)
            plans[fid] = seq

        # Processors: receive from counter → chop → plate → deliver
        for i, pid in enumerate(processors):
            seq = []
            # Divide ingredients among processors
            my_ings = self.ingredients[i::len(processors)]
            for ing in my_ings:
                seq.extend([GO_TO_COUNTER, KNIFE_ACTIONS[i % len(KNIFE_ACTIONS)], CHOP_ACTION])
            seq.extend([PLATE_ACTIONS[i % len(PLATE_ACTIONS)], DELIVER_ACTION])
            plans[pid] = seq

        return plans

    def get_current_subtask(self, agent_id: int, progress: int,
                            plans: Dict[int, List[int]]) -> int:
        """Get current subtask for an agent given its progress."""
        seq = plans.get(agent_id, [STAY_ACTION])
        if progress < len(seq):
            return seq[progress]
        return STAY_ACTION
