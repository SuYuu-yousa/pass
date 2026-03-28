"""
SubtaskPlanner: 把任务分配翻译为 macro action 序列。

根据 task_name 和 env_state，为每个 agent 生成有序的 subtask 序列。
subtask_id 直接对应 Overcooked macro action index (0-13)。

Map A macro actions:
  0: stay, 1: get_tomato, 2: get_lettuce, 3: get_onion,
  4: get_plate_1, 5: get_plate_2, 6: go_to_knife_1, 7: go_to_knife_2,
  8: deliver, 9: chop, 10-13: right/down/left/up
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Ingredient → fetch action ID
INGREDIENT_ACTION = {
    "lettuce": 2,
    "tomato": 1,
    "onion": 3,
}

# Knife action IDs
KNIFE_ACTIONS = [6, 7]  # go_to_knife_1, go_to_knife_2
CHOP_ACTION = 9
PLATE_ACTIONS = [4, 5]  # get_plate_1, get_plate_2
DELIVER_ACTION = 8
STAY_ACTION = 0


class SubtaskPlanner:
    """Rule-based subtask sequence generator.

    Given a task and env_state, produces a subtask sequence (list of
    macro action IDs) for each agent. The sequences are coordinated
    to avoid conflicts (e.g. two agents going to the same knife).
    """

    def __init__(self, task_name: str = "", n_action: int = 14):
        self.task_name = task_name.lower()
        self.n_action = n_action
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

        Args:
            env_state: Dict from worker get_env_state (can be None).
            n_agent: Number of agents.

        Returns:
            {agent_id: [subtask_id, ...]} where subtask_id is macro action index.
        """
        if env_state is not None:
            return self._plan_from_state(env_state, n_agent)
        return self._plan_default(n_agent)

    def _plan_default(self, n_agent: int) -> Dict[int, List[int]]:
        """Default plan based on task ingredients only (no env_state)."""
        plans = {}
        for i in range(n_agent):
            if i < len(self.ingredients):
                # Agent i handles ingredient i: fetch → knife → chop
                ing = self.ingredients[i]
                fetch = INGREDIENT_ACTION[ing]
                knife = KNIFE_ACTIONS[i % len(KNIFE_ACTIONS)]
                plans[i] = [fetch, knife, CHOP_ACTION]
            else:
                # Extra agents: plate and deliver
                plate = PLATE_ACTIONS[(i - len(self.ingredients)) % len(PLATE_ACTIONS)]
                plans[i] = [plate, DELIVER_ACTION]
        return plans

    def _plan_from_state(self, env_state: Dict, n_agent: int
                         ) -> Dict[int, List[int]]:
        """State-aware plan: check what's already done and plan remaining work."""
        items = env_state.get("items", [])

        # Classify ingredients by status
        needs_fetch = []   # not yet picked up / not on knife
        needs_chop = []    # on knife but not fully chopped
        done = []          # fully chopped

        for item in items:
            item_type = item.get("type", "").lower()
            matched_ing = None
            for ing in self.ingredients:
                if ing in item_type:
                    matched_ing = ing
                    break
            if matched_ing is None:
                continue

            chopped = item.get("chopped")
            required = item.get("required")
            if chopped is not None and required is not None:
                if chopped >= required:
                    done.append(matched_ing)
                else:
                    needs_chop.append(matched_ing)
            # Items without chop info are either not food or not on knife

        done_set = set(done)
        chop_set = set(needs_chop)
        remaining = [ing for ing in self.ingredients
                     if ing not in done_set and ing not in chop_set]

        # Build plans
        plans = {}
        task_queue = []

        # Priority 1: ingredients that need fetching
        for ing in remaining:
            fetch = INGREDIENT_ACTION[ing]
            task_queue.append(("fetch_chop", [fetch]))

        # Priority 2: ingredients being chopped (just need chop)
        for ing in needs_chop:
            task_queue.append(("chop", [CHOP_ACTION]))

        # Priority 3: if all chopped, plate and deliver
        if not remaining and not needs_chop:
            task_queue.append(("deliver", [PLATE_ACTIONS[0], DELIVER_ACTION]))

        # Assign tasks to agents round-robin
        for i in range(n_agent):
            if i < len(task_queue):
                task_type, base_seq = task_queue[i]
                if task_type == "fetch_chop":
                    knife = KNIFE_ACTIONS[i % len(KNIFE_ACTIONS)]
                    plans[i] = base_seq + [knife, CHOP_ACTION]
                else:
                    plans[i] = base_seq
            elif len(done) >= len(self.ingredients):
                # All ingredients done, help with plating
                plate = PLATE_ACTIONS[i % len(PLATE_ACTIONS)]
                plans[i] = [plate, DELIVER_ACTION]
            else:
                # Wait
                plans[i] = [STAY_ACTION]

        return plans

    def get_current_subtask(self, agent_id: int, progress: int,
                            plans: Dict[int, List[int]]) -> int:
        """Get the current subtask for an agent given its progress.

        Args:
            agent_id: Agent index.
            progress: Current step in the subtask sequence (0-indexed).
            plans: The plan dict from plan().

        Returns:
            macro action ID for the current subtask, or STAY if done.
        """
        seq = plans.get(agent_id, [STAY_ACTION])
        if progress < len(seq):
            return seq[progress]
        return STAY_ACTION  # sequence completed, wait
