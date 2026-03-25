"""
StateTextualizer: Convert serialized environment state to structured natural language.

Used by SMC to provide context to LLM for goal generation.
The env state dict comes from the pass_worker's get_env_state command.
"""

import logging
from typing import Dict

logger = logging.getLogger(__name__)


class StateTextualizer:
    """Convert worker env_state_dict to structured text for LLM prompts."""

    def __init__(self, task_name: str, map_type: str = "A", max_steps: int = 200):
        self.task_name = task_name
        self.map_type = map_type
        self.max_steps = max_steps

    def textualize(self, env_state: Dict) -> str:
        """Convert env_state_dict to structured natural language description.

        Args:
            env_state: Dict from pass_worker get_env_state command with keys:
                - agents: List[{x, y, holding, macro_action_done}]
                - items: List[{type, x, y, chopped, required}]
                - step: int
                - n_delivery: int
                - task: str

        Returns:
            Structured text description of the environment state.
        """
        lines = []

        # Task and progress
        step = env_state.get("step", 0)
        n_delivery = env_state.get("n_delivery", 0)
        task = env_state.get("task", self.task_name)
        lines.append(f"Task: Prepare and deliver '{task}' on Map {self.map_type}.")
        lines.append(f"Progress: Step {step}/{self.max_steps}, "
                      f"Deliveries completed: {n_delivery}.")
        lines.append("")

        # Agents
        agents = env_state.get("agents", [])
        lines.append(f"Agents ({len(agents)}):")
        colors = ["Green", "Rose", "Blue"]
        for i, agent in enumerate(agents):
            color = colors[i] if i < len(colors) else f"Agent{i}"
            holding = agent.get("holding") or "nothing"
            mac_done = agent.get("macro_action_done", False)
            status = "idle" if mac_done else "executing macro-action"
            lines.append(f"  Agent {i} ({color}): pos=({agent['x']},{agent['y']}), "
                          f"holding={holding}, status={status}")
        lines.append("")

        # Items
        items = env_state.get("items", [])
        if items:
            lines.append("Items:")
            for item in items:
                item_type = item.get("type", "Unknown")
                chopped = item.get("chopped")
                required = item.get("required")
                chop_str = ""
                if chopped is not None and required is not None:
                    if chopped >= required:
                        chop_str = " [chopped]"
                    else:
                        chop_str = f" [chopping {chopped}/{required}]"
                lines.append(f"  {item_type}: pos=({item['x']},{item['y']}){chop_str}")

        return "\n".join(lines)
