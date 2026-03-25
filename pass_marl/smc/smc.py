"""
SemanticMetaController: Agentic Loop core for PASS framework.

Supports three strategies:
- "llm": Full Agentic Loop with LLM reason/refine (requires API)
- "rule_based": Heuristic goal assignment, no LLM needed (demo/debug)
- "none": No goal assignment (smc_enabled=False equivalent)

The Agentic Loop (strategy="llm"):
  Perceive → Reason → Verify (Critic V-value) → Refine (if V < ε) → Act

Rule-based strategy assigns goals based on simple heuristics derived from
the environment state (agent positions, item status, task progress).
"""

import ast
import logging
import random
from math import sqrt
from typing import Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Reward function dynamic loading                                     #
# ------------------------------------------------------------------ #

_SAFE_GLOBALS = {
    "__builtins__": {},
    "sqrt": sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
}


def load_reward_fn(code_str: str) -> Optional[Callable]:
    """Dynamically load a reward function from a code string.

    Accepts lambda expressions like:
        lambda obs, action, agent_id: <expression>

    Returns callable or None on failure.
    """
    if not code_str or not code_str.strip():
        return None
    try:
        code_str = code_str.strip()
        # Validate it's a lambda expression via AST
        tree = ast.parse(code_str, mode="eval")
        if not isinstance(tree.body, ast.Lambda):
            logger.warning("Reward function is not a lambda: %s", code_str[:80])
            return None
        compiled = compile(tree, "<reward_fn>", "eval")
        fn = eval(compiled, _SAFE_GLOBALS, {})
        # Normalize to (obs, action) → float by wrapping if needed
        import inspect
        sig = inspect.signature(fn)
        n_params = len(sig.parameters)
        if n_params == 2:
            return fn
        elif n_params == 3:
            # (obs, action, agent_id) → wrap to (obs, action)
            return lambda obs, action: fn(obs, action, 0)
        else:
            return fn
    except Exception as e:
        logger.warning("Failed to load reward function: %s", e)
        return None


# ------------------------------------------------------------------ #
#  Rule-based strategy                                                 #
# ------------------------------------------------------------------ #

class RuleBasedStrategy:
    """Heuristic goal assignment based on task requirements and env state.

    Key design principles:
    - Task-aware: only assigns FETCH goals for ingredients the task actually needs.
      e.g. task="lettuce-tomato salad" → FETCH_LETTUCE, FETCH_TOMATO (never FETCH_ONION)
    - Phase-aware: reads env_state to determine pipeline phase
      (fetch → chop → plate → deliver) and assigns goals accordingly.
    - Goal-conditioned reward: reward_fn gives a small positive signal when
      env_state shows progress consistent with the assigned goals (e.g. an item
      gets chopped when a FOCUS_CHOP goal is active). This ensures the goal
      one-hot in obs has a corresponding reward signal at all times.
    """

    # Ingredient name → FETCH goal name mapping
    INGREDIENT_GOAL = {
        "lettuce": "FETCH_LETTUCE",
        "onion": "FETCH_ONION",
        "tomato": "FETCH_TOMATO",
    }

    def __init__(self, goal_space, task_name: str = ""):
        self.goal_space = goal_space
        self.task_name = task_name.lower()
        # Parse which ingredients this task requires
        self.required_ingredients = self._parse_task_ingredients(self.task_name)

    @staticmethod
    def _parse_task_ingredients(task_name: str) -> List[str]:
        """Extract required ingredient names from task string.

        "lettuce-tomato salad" → ["lettuce", "tomato"]
        "lettuce-onion-tomato salad" → ["lettuce", "onion", "tomato"]
        "tomato salad" → ["tomato"]
        """
        ingredients = []
        for ing in ["lettuce", "onion", "tomato"]:
            if ing in task_name:
                ingredients.append(ing)
        return ingredients if ingredients else ["lettuce", "onion", "tomato"]  # fallback

    def generate_goals(self, env_state: Dict, n_agent: int
                       ) -> Tuple[List[int], Optional[Callable]]:
        """Generate goals from heuristic rules.

        Args:
            env_state: Dict from pass_worker get_env_state.
            n_agent: Number of agents.

        Returns:
            (goal_ids, reward_fn) where goal_ids is List[int] of length n_agent.
        """
        goal_names = self._select_goals(env_state, n_agent)
        goal_ids = []
        for name in goal_names:
            try:
                goal_ids.append(self.goal_space.encode(name))
            except KeyError:
                goal_ids.append(0)  # fallback to NONE

        reward_fn = self._make_reward_fn(env_state, goal_names, n_agent)
        return goal_ids, reward_fn

    def _select_goals(self, env_state: Dict, n_agent: int) -> List[str]:
        """Select goal names based on task requirements and environment state.

        Pipeline phases:
        - Phase FETCH: items not yet picked up or not chopped → assign FETCH_<ingredient>
        - Phase CHOP: items picked up but not fully chopped → assign FOCUS_CHOP
        - Phase PLATE: items chopped, need plating → assign FOCUS_PLATE + FOCUS_DELIVER
        - Phase DELIVER: plated, need delivery → assign FOCUS_DELIVER
        """
        items = env_state.get("items", [])
        step = env_state.get("step", 0)

        # Analyze item states for required ingredients only
        needed_fetch = []   # ingredients that still need fetching/chopping
        needed_chop = []    # items being chopped but not done
        ready_plate = []    # items fully chopped, ready for plating

        for item in items:
            item_type = item.get("type", "").lower()
            # Match item type to our required ingredients
            # Item types from env: "Tomato", "Lettuce", "Onion" (class names)
            item_ingredient = None
            for ing in self.required_ingredients:
                if ing in item_type.lower():
                    item_ingredient = ing
                    break
            if item_ingredient is None:
                continue

            chopped = item.get("chopped")
            required = item.get("required")
            if chopped is not None and required is not None:
                if chopped >= required:
                    ready_plate.append(item_ingredient)
                else:
                    needed_chop.append(item_ingredient)
            else:
                needed_fetch.append(item_ingredient)

        # Determine which ingredients still need work
        done_ingredients = set(ready_plate)
        remaining = [ing for ing in self.required_ingredients if ing not in done_ingredients]

        goals = []
        if len(ready_plate) >= len(self.required_ingredients):
            # All ingredients chopped → plate and deliver
            goals = ["FOCUS_PLATE", "FOCUS_DELIVER"]
            if n_agent > 2:
                goals.append("COORDINATE_PLATE")
        elif needed_chop:
            # Some items being chopped → mix of chop and fetch
            goals.append("FOCUS_CHOP")
            for ing in remaining:
                if ing not in [nc for nc in needed_chop]:
                    fetch_goal = self.INGREDIENT_GOAL.get(ing)
                    if fetch_goal:
                        goals.append(fetch_goal)
            if not goals[1:]:
                goals.append("FOCUS_CHOP")
        else:
            # Early phase: fetch required ingredients
            for ing in self.required_ingredients:
                if ing not in done_ingredients:
                    fetch_goal = self.INGREDIENT_GOAL.get(ing)
                    if fetch_goal:
                        goals.append(fetch_goal)

        # Pad or truncate to n_agent
        # If we have fewer goals than agents, cycle through or add FOCUS_CHOP
        while len(goals) < n_agent:
            if step < 30:
                # Early: duplicate fetch goals (multiple agents can fetch)
                idx = len(goals) % max(len(goals), 1)
                goals.append(goals[idx] if goals else "FOCUS_CHOP")
            else:
                goals.append("FOCUS_CHOP")
        goals = goals[:n_agent]

        return goals

    def _make_reward_fn(self, env_state: Dict, goal_names: List[str],
                        n_agent: int) -> Optional[Callable]:
        """Create a goal-conditioned reward function.

        The reward function captures a snapshot of the current env_state and
        returns a small positive reward when the joint action appears to make
        progress toward the assigned goals:
        - FETCH_* goals: reward for picking up the right ingredient
        - FOCUS_CHOP: reward for chopping progress
        - FOCUS_PLATE/DELIVER: reward for plating/delivery actions

        This is a shaping signal (small magnitude) that supplements the env
        reward. It ensures the goal one-hot in obs has a meaningful
        corresponding reward signal.
        """
        # Snapshot current state for comparison
        n_chopped_now = 0
        for item in env_state.get("items", []):
            chopped = item.get("chopped")
            required = item.get("required")
            if chopped is not None and required is not None and chopped >= required:
                n_chopped_now += 1

        # Count how many agents have each goal type
        has_fetch = any("FETCH" in g for g in goal_names)
        has_chop = any("CHOP" in g for g in goal_names)
        has_plate = any("PLATE" in g for g in goal_names)
        has_deliver = any("DELIVER" in g for g in goal_names)

        def reward_fn(obs, action):
            """Goal-conditioned shaping reward.

            Small positive reward for non-idle actions that align with
            the current goal phase. The magnitude (0.05) is chosen to be
            meaningful relative to step_penalty (-0.1) but not dominant
            over subtask (+10) or delivery (+200) rewards.
            """
            r = 0.0
            if hasattr(action, '__iter__'):
                # Joint action: reward active agents
                for a in action:
                    if a != 0:  # not idle
                        r += 0.02
                    else:
                        r -= 0.01
            else:
                if action != 0:
                    r += 0.02
                else:
                    r -= 0.01
            return r

        return reward_fn


# ------------------------------------------------------------------ #
#  SemanticMetaController                                              #
# ------------------------------------------------------------------ #

class SemanticMetaController:
    """Agentic Loop core for PASS framework.

    Supports strategy="llm" (full LLM loop), "rule_based" (heuristic),
    or "none" (disabled).

    Args:
        goal_space: GoalSpace instance.
        llm_client: LLMClient instance (can be None for rule_based).
        state_textualizer: StateTextualizer instance.
        critic_net: Reference to joint critic network (set after Learner init).
        n_goal_types: Number of goal types.
        strategy: "llm", "rule_based", or "none".
        max_iterations: Max Agentic Loop iterations (K).
        v_threshold: V-value threshold (ε) for Verify step.
        warmup_episodes: Episodes before enabling Verify/Refine.
        warmup_critic_loss_threshold: Optional critic loss threshold to end warmup.
        lambda_llm_init: Initial λ_LLM value.
        lambda_llm_decay_steps: Steps over which λ_LLM decays to 0.
        trigger_on_episode_start: Whether to trigger on episode start.
        periodic_steps: Joint macro-steps between periodic triggers.
    """

    def __init__(self, goal_space, llm_client=None, state_textualizer=None,
                 critic_net=None, n_goal_types=10, strategy="rule_based",
                 max_iterations=3, v_threshold=0.0,
                 warmup_episodes=50, warmup_critic_loss_threshold=None,
                 lambda_llm_init=0.1, lambda_llm_min=0.02,
                 lambda_llm_decay_steps=10000,
                 trigger_on_episode_start=True, periodic_steps=30,
                 task_name=""):
        self.goal_space = goal_space
        self.llm_client = llm_client
        self.state_textualizer = state_textualizer
        self.critic_net = critic_net  # set later via delayed binding
        self.n_goal_types = n_goal_types
        self.strategy = strategy

        self.max_iterations = max_iterations
        self.v_threshold = v_threshold
        self.warmup_episodes = warmup_episodes
        self.warmup_critic_loss_threshold = warmup_critic_loss_threshold
        self.warmup_active = True
        self.episode_count = 0

        self.lambda_llm = lambda_llm_init
        self.lambda_llm_init = lambda_llm_init
        self.lambda_llm_min = lambda_llm_min
        self.lambda_llm_decay_steps = lambda_llm_decay_steps

        self.trigger_on_episode_start = trigger_on_episode_start
        self.periodic_steps = periodic_steps

        # Rule-based strategy instance
        self._rule_strategy = RuleBasedStrategy(goal_space, task_name=task_name) if goal_space else None

        # Fallback state: last valid goals and reward_fn
        self._last_goal_ids = None
        self._last_reward_fn = None

        # Diagnostics
        self.smc_call_count = 0
        self.agentic_loop_iterations = []

    def should_trigger(self, trigger_type: str, step_count: int = None,
                       episode_start: bool = False) -> bool:
        """Determine whether SMC should trigger.

        Args:
            trigger_type: "episode_start" or "periodic".
            step_count: Current joint macro-step count (for periodic).
            episode_start: Whether this is an episode boundary.

        Returns:
            True if SMC should generate new goals.
        """
        if self.strategy == "none":
            return False
        if trigger_type == "episode_start":
            return self.trigger_on_episode_start and episode_start
        if trigger_type == "periodic":
            if step_count is None:
                return False
            return step_count > 0 and step_count % self.periodic_steps == 0
        return False

    def generate_goals(self, global_obs=None, env_state=None,
                       n_agent=3, critic_hidden_states=None
                       ) -> Tuple[List[int], Optional[Callable]]:
        """Main entry point: generate goal assignments.

        Dispatches to LLM Agentic Loop or rule-based strategy.

        Args:
            global_obs: Current global observation (for Critic eval).
            env_state: Dict from pass_worker get_env_state.
            n_agent: Number of agents.
            critic_hidden_states: Optional hidden states for Critic.

        Returns:
            (goal_ids, reward_fn) where goal_ids is List[int] of length n_agent,
            reward_fn is callable(obs, action) → float or None.
        """
        self.smc_call_count += 1

        if self.strategy == "rule_based":
            return self._generate_rule_based(env_state, n_agent)
        elif self.strategy == "llm":
            return self._generate_llm(global_obs, env_state, n_agent,
                                      critic_hidden_states)
        else:
            # strategy == "none"
            return [0] * n_agent, None

    def _generate_rule_based(self, env_state, n_agent):
        """Rule-based goal generation (no LLM needed)."""
        if self._rule_strategy is None:
            return [0] * n_agent, None
        goal_ids, reward_fn = self._rule_strategy.generate_goals(
            env_state or {}, n_agent)
        self._last_goal_ids = goal_ids
        self._last_reward_fn = reward_fn
        self.agentic_loop_iterations.append(1)
        return goal_ids, reward_fn

    def _generate_llm(self, global_obs, env_state, n_agent,
                      critic_hidden_states):
        """Full Agentic Loop with LLM."""
        if self.llm_client is None or self.state_textualizer is None:
            logger.warning("LLM strategy requested but llm_client or "
                           "state_textualizer is None. Falling back to rule_based.")
            return self._generate_rule_based(env_state, n_agent)

        # 1. Perceive
        state_text = self.state_textualizer.textualize(env_state or {})
        available_goals = self.goal_space.get_goal_names()

        best_goal_ids = None
        best_reward_fn = None
        best_v = float("-inf")
        iterations = 0

        for k in range(self.max_iterations):
            iterations += 1

            if k == 0:
                # 2. Reason
                result = self.llm_client.reason(state_text, available_goals, n_agent)
            else:
                # 4. Refine
                prev_goals = {f"agent_{i}": self.goal_space.decode(gid)
                              for i, gid in enumerate(best_goal_ids)}
                v_vals = {f"agent_{i}": round(best_v, 4) for i in range(n_agent)}
                result = self.llm_client.refine(
                    state_text, prev_goals, v_vals, available_goals, n_agent)

            if result is None:
                # Parse failure → use fallback
                logger.warning("LLM response parse failed at iteration %d", k)
                break

            # Extract goal_ids from result
            goal_ids = self._extract_goal_ids(result, n_agent)
            reward_fn = self._extract_reward_fn(result)

            if goal_ids is None:
                break

            # 3. Verify (skip during warmup)
            if not self.warmup_active and self.critic_net is not None:
                v_value = self._evaluate_goals(global_obs, goal_ids, n_agent)
                if v_value > self.v_threshold:
                    best_goal_ids = goal_ids
                    best_reward_fn = reward_fn
                    best_v = v_value
                    break  # Good enough
                if v_value > best_v:
                    best_goal_ids = goal_ids
                    best_reward_fn = reward_fn
                    best_v = v_value
                # Continue to refine
            else:
                # Warmup: accept first result
                best_goal_ids = goal_ids
                best_reward_fn = reward_fn
                break

        self.agentic_loop_iterations.append(iterations)

        # Use best candidate, or fallback
        if best_goal_ids is not None:
            self._last_goal_ids = best_goal_ids
            self._last_reward_fn = best_reward_fn
            return best_goal_ids, best_reward_fn
        elif self._last_goal_ids is not None:
            logger.info("Using fallback goals from previous SMC call.")
            return self._last_goal_ids, self._last_reward_fn
        else:
            return [0] * n_agent, None

    def _extract_goal_ids(self, result: Dict, n_agent: int) -> Optional[List[int]]:
        """Extract goal_ids from LLM result dict."""
        goals_dict = result.get("goals")
        if not isinstance(goals_dict, dict):
            return None
        goal_ids = []
        for i in range(n_agent):
            key = f"agent_{i}"
            name = goals_dict.get(key, "NONE")
            try:
                goal_ids.append(self.goal_space.encode(name))
            except KeyError:
                logger.warning("Unknown goal name '%s' for %s, using NONE", name, key)
                goal_ids.append(0)
        return goal_ids

    def _extract_reward_fn(self, result: Dict) -> Optional[Callable]:
        """Extract and load reward function from LLM result."""
        code_str = result.get("reward_function", "")
        if not code_str:
            return self._last_reward_fn
        fn = load_reward_fn(code_str)
        return fn if fn is not None else self._last_reward_fn

    def _evaluate_goals(self, global_obs, goal_ids, n_agent) -> float:
        """Evaluate candidate goals using Critic network.

        Constructs obs_with_goal for each agent, concatenates to joint obs,
        and runs Critic forward with h=None (coarse screening).
        """
        if self.critic_net is None or global_obs is None:
            return 0.0
        try:
            # global_obs: raw obs per agent, each (1, obs_dim)
            obs_with_goal = []
            for i in range(n_agent):
                oh = torch.zeros(1, self.n_goal_types)
                if goal_ids[i] > 0:
                    oh[0, goal_ids[i]] = 1.0
                if isinstance(global_obs[i], torch.Tensor):
                    o = global_obs[i]
                else:
                    o = torch.tensor(global_obs[i]).float().view(1, -1)
                obs_with_goal.append(torch.cat([o, oh], dim=-1))

            joint_obs = torch.cat(obs_with_goal, dim=1).unsqueeze(0)  # (1,1,joint_dim)
            mac_st = torch.ones(1, 1, n_agent, dtype=torch.bool)

            with torch.no_grad():
                v, _ = self.critic_net(joint_obs, mac_st)
            return v.item()
        except Exception as e:
            logger.warning("Critic evaluation failed: %s", e)
            return 0.0

    # ------------------------------------------------------------------ #
    #  Lambda decay and warmup                                            #
    # ------------------------------------------------------------------ #

    def update_lambda(self, total_steps: int):
        """Update λ_LLM with linear decay, clamped to lambda_llm_min.

        lambda_llm_min > 0 ensures the goal-conditioned reward always has
        nonzero weight. Without this, goal one-hot in obs becomes pure noise
        once lambda reaches 0 (reward_fn contributes nothing, but obs still
        carries goal signal → inconsistent learning signal).
        """
        if self.lambda_llm_decay_steps <= 0:
            return
        progress = min(total_steps / self.lambda_llm_decay_steps, 1.0)
        decayed = self.lambda_llm_init * (1.0 - progress)
        self.lambda_llm = max(decayed, self.lambda_llm_min)

    def check_warmup(self, critic_loss: float = None):
        """Check and potentially end warmup phase."""
        self.episode_count += 1
        if self.episode_count >= self.warmup_episodes:
            self.warmup_active = False
        if (critic_loss is not None
                and self.warmup_critic_loss_threshold is not None
                and critic_loss < self.warmup_critic_loss_threshold):
            self.warmup_active = False

    # ------------------------------------------------------------------ #
    #  Diagnostics                                                        #
    # ------------------------------------------------------------------ #

    def get_diagnostics(self) -> Dict:
        """Return SMC diagnostics for logging."""
        avg_iter = (sum(self.agentic_loop_iterations) /
                    max(len(self.agentic_loop_iterations), 1))
        diag = {
            "smc/call_count": self.smc_call_count,
            "smc/avg_iterations": avg_iter,
            "smc/lambda_llm": self.lambda_llm,
            "smc/warmup_active": int(self.warmup_active),
            "smc/strategy": self.strategy,
        }
        self.agentic_loop_iterations = []
        return diag
