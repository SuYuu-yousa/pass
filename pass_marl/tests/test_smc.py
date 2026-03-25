"""
Tests for SMC module (Task 7.5).

Tests StateTextualizer, RuleBasedStrategy, SemanticMetaController,
LLMClient JSON parsing, lambda decay, warmup, and should_trigger.
"""

import json
import pytest
import torch

from pass_marl.goal.goal_space import GoalSpace
from pass_marl.smc.state_text import StateTextualizer
from pass_marl.smc.smc import (
    SemanticMetaController,
    RuleBasedStrategy,
    load_reward_fn,
)
from pass_marl.smc.llm_client import LLMClient


# ============================================================
# Fixtures
# ============================================================

def make_env_state(step=50, n_delivery=0, n_unchopped=3, n_chopped=0):
    """Create a synthetic env_state dict."""
    items = []
    for i in range(n_unchopped):
        items.append({
            "type": "Tomato", "x": 1 + i, "y": 1,
            "chopped": 0, "required": 3,
        })
    for i in range(n_chopped):
        items.append({
            "type": "Lettuce", "x": 3 + i, "y": 2,
            "chopped": 3, "required": 3,
        })
    return {
        "agents": [
            {"x": 0, "y": 0, "holding": None, "macro_action_done": True},
            {"x": 2, "y": 2, "holding": "Tomato", "macro_action_done": False},
            {"x": 4, "y": 4, "holding": None, "macro_action_done": True},
        ],
        "items": items,
        "step": step,
        "n_delivery": n_delivery,
        "task": "lettuce-onion-tomato salad",
    }


# ============================================================
# StateTextualizer tests
# ============================================================

class TestStateTextualizer:
    def test_textualize_contains_agents(self):
        st = StateTextualizer("lettuce-onion-tomato salad", "A", 200)
        text = st.textualize(make_env_state())
        assert "Agent 0" in text
        assert "Agent 1" in text
        assert "Agent 2" in text

    def test_textualize_contains_task(self):
        st = StateTextualizer("lettuce-onion-tomato salad", "A", 200)
        text = st.textualize(make_env_state())
        assert "lettuce-onion-tomato salad" in text

    def test_textualize_contains_progress(self):
        st = StateTextualizer("test", "B", 200)
        text = st.textualize(make_env_state(step=100, n_delivery=2))
        assert "100" in text
        assert "2" in text

    def test_textualize_contains_items(self):
        st = StateTextualizer("test", "A", 200)
        text = st.textualize(make_env_state(n_unchopped=1, n_chopped=1))
        assert "Tomato" in text
        assert "Lettuce" in text
        assert "[chopped]" in text

    def test_textualize_holding_info(self):
        st = StateTextualizer("test", "A", 200)
        text = st.textualize(make_env_state())
        assert "holding=Tomato" in text
        assert "holding=nothing" in text

    def test_textualize_empty_state(self):
        st = StateTextualizer("test", "A", 200)
        text = st.textualize({})
        assert "Task:" in text


# ============================================================
# RuleBasedStrategy tests
# ============================================================

class TestRuleBasedStrategy:
    TASK = "lettuce-onion-tomato salad"

    def test_returns_correct_n_goals(self):
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        goal_ids, reward_fn = rbs.generate_goals(make_env_state(), n_agent=3)
        assert len(goal_ids) == 3

    def test_goal_ids_are_valid(self):
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        goal_ids, _ = rbs.generate_goals(make_env_state(), n_agent=3)
        for gid in goal_ids:
            assert 0 <= gid < gs.n_types

    def test_no_none_goals_assigned(self):
        """Rule-based should assign actual goals, not NONE."""
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        goal_ids, _ = rbs.generate_goals(make_env_state(), n_agent=3)
        assert all(gid > 0 for gid in goal_ids)

    def test_reward_fn_callable(self):
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        _, reward_fn = rbs.generate_goals(make_env_state(), n_agent=3)
        assert reward_fn is not None
        assert callable(reward_fn)
        # Test it doesn't crash
        r = reward_fn([0]*32, 0)
        assert isinstance(r, (int, float))

    def test_different_phases_different_goals(self):
        """Different env states should produce different goal assignments."""
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        goals_early, _ = rbs.generate_goals(
            make_env_state(step=10, n_unchopped=3, n_chopped=0), n_agent=3)
        goals_late, _ = rbs.generate_goals(
            make_env_state(step=100, n_unchopped=0, n_chopped=3), n_agent=3)
        # At least some goals should differ between early and late phases
        assert goals_early != goals_late

    def test_handles_single_agent(self):
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        goal_ids, _ = rbs.generate_goals(make_env_state(), n_agent=1)
        assert len(goal_ids) == 1

    def test_handles_many_agents(self):
        gs = GoalSpace()
        rbs = RuleBasedStrategy(gs, task_name=self.TASK)
        goal_ids, _ = rbs.generate_goals(make_env_state(), n_agent=5)
        assert len(goal_ids) == 5

    def test_task_aware_goals(self):
        """Goals should only reference ingredients needed by the task."""
        gs = GoalSpace()
        # Task only needs lettuce + tomato
        rbs = RuleBasedStrategy(gs, task_name="lettuce-tomato salad")
        goal_ids, _ = rbs.generate_goals(
            make_env_state(step=5, n_unchopped=2, n_chopped=0), n_agent=2)
        goal_names = [gs.decode(gid) for gid in goal_ids]
        # Should NOT assign FETCH_ONION for a lettuce-tomato task
        assert "FETCH_ONION" not in goal_names


# ============================================================
# load_reward_fn tests
# ============================================================

class TestLoadRewardFn:
    def test_valid_lambda_2args(self):
        fn = load_reward_fn("lambda obs, action: -0.01 if action == 0 else 0.0")
        assert fn is not None
        assert fn([0]*32, 0) == -0.01
        assert fn([0]*32, 1) == 0.0

    def test_valid_lambda_3args(self):
        fn = load_reward_fn("lambda obs, action, agent_id: 1.0")
        assert fn is not None
        assert fn([0]*32, 0) == 1.0

    def test_invalid_code_returns_none(self):
        fn = load_reward_fn("not a lambda")
        assert fn is None

    def test_empty_string_returns_none(self):
        fn = load_reward_fn("")
        assert fn is None

    def test_none_returns_none(self):
        fn = load_reward_fn(None)
        assert fn is None

    def test_math_functions_available(self):
        fn = load_reward_fn("lambda obs, act: sqrt(abs(obs[0]))")
        assert fn is not None
        assert fn([4.0]*32, 0) == 2.0


# ============================================================
# SemanticMetaController tests
# ============================================================

class TestSMCRuleBased:
    """Test SMC with strategy='rule_based' (no LLM needed)."""

    def test_generate_goals_returns_valid(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based", n_goal_types=gs.n_types)
        goal_ids, reward_fn = smc.generate_goals(
            env_state=make_env_state(), n_agent=3)
        assert len(goal_ids) == 3
        assert all(0 <= gid < gs.n_types for gid in goal_ids)

    def test_smc_call_count_increments(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based", n_goal_types=gs.n_types)
        assert smc.smc_call_count == 0
        smc.generate_goals(env_state=make_env_state(), n_agent=3)
        assert smc.smc_call_count == 1
        smc.generate_goals(env_state=make_env_state(), n_agent=3)
        assert smc.smc_call_count == 2

    def test_strategy_none_returns_zeros(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="none", n_goal_types=gs.n_types)
        goal_ids, reward_fn = smc.generate_goals(
            env_state=make_env_state(), n_agent=3)
        assert goal_ids == [0, 0, 0]
        assert reward_fn is None


class TestSMCShouldTrigger:
    def test_episode_start_trigger(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based",
            trigger_on_episode_start=True)
        assert smc.should_trigger("episode_start", episode_start=True)
        assert not smc.should_trigger("episode_start", episode_start=False)

    def test_periodic_trigger(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based", periodic_steps=10)
        assert not smc.should_trigger("periodic", step_count=5)
        assert smc.should_trigger("periodic", step_count=10)
        assert smc.should_trigger("periodic", step_count=20)
        assert not smc.should_trigger("periodic", step_count=0)

    def test_none_strategy_never_triggers(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="none")
        assert not smc.should_trigger("episode_start", episode_start=True)
        assert not smc.should_trigger("periodic", step_count=100)


class TestSMCLambdaDecay:
    def test_linear_decay(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based",
            lambda_llm_init=1.0, lambda_llm_min=0.0,
            lambda_llm_decay_steps=100)
        assert smc.lambda_llm == 1.0
        smc.update_lambda(50)
        assert abs(smc.lambda_llm - 0.5) < 1e-6
        smc.update_lambda(100)
        assert abs(smc.lambda_llm - 0.0) < 1e-6

    def test_decay_clamps_at_min(self):
        """lambda_llm should not decay below lambda_llm_min."""
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based",
            lambda_llm_init=1.0, lambda_llm_min=0.05,
            lambda_llm_decay_steps=100)
        smc.update_lambda(200)  # well beyond decay steps
        assert abs(smc.lambda_llm - 0.05) < 1e-6

    def test_decay_clamps_at_zero_when_min_is_zero(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based",
            lambda_llm_init=0.5, lambda_llm_min=0.0,
            lambda_llm_decay_steps=100)
        smc.update_lambda(200)  # beyond decay steps
        assert smc.lambda_llm == 0.0


class TestSMCWarmup:
    def test_warmup_ends_after_episodes(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based", warmup_episodes=3)
        assert smc.warmup_active
        smc.check_warmup()
        smc.check_warmup()
        assert smc.warmup_active
        smc.check_warmup()  # 3rd call
        assert not smc.warmup_active

    def test_warmup_ends_on_critic_loss(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based",
            warmup_episodes=1000,
            warmup_critic_loss_threshold=0.5)
        assert smc.warmup_active
        smc.check_warmup(critic_loss=1.0)
        assert smc.warmup_active
        smc.check_warmup(critic_loss=0.3)
        assert not smc.warmup_active


class TestSMCDiagnostics:
    def test_diagnostics_keys(self):
        gs = GoalSpace()
        smc = SemanticMetaController(
            goal_space=gs, strategy="rule_based", n_goal_types=gs.n_types)
        smc.generate_goals(env_state=make_env_state(), n_agent=3)
        diag = smc.get_diagnostics()
        assert "smc/call_count" in diag
        assert "smc/avg_iterations" in diag
        assert "smc/lambda_llm" in diag
        assert "smc/warmup_active" in diag
        assert "smc/strategy" in diag
        assert diag["smc/strategy"] == "rule_based"


# ============================================================
# LLMClient JSON parsing tests (no actual API calls)
# ============================================================

class TestLLMClientParsing:
    def test_parse_valid_json(self):
        client = LLMClient()
        result = client._parse_response('{"goals": {"agent_0": "FOCUS_CHOP"}}')
        assert result is not None
        assert result["goals"]["agent_0"] == "FOCUS_CHOP"

    def test_parse_json_in_code_block(self):
        client = LLMClient()
        raw = '```json\n{"goals": {"agent_0": "FOCUS_CHOP"}}\n```'
        result = client._parse_response(raw)
        assert result is not None
        assert result["goals"]["agent_0"] == "FOCUS_CHOP"

    def test_parse_invalid_json_returns_none(self):
        client = LLMClient()
        result = client._parse_response("not json at all")
        assert result is None

    def test_parse_none_returns_none(self):
        client = LLMClient()
        result = client._parse_response(None)
        assert result is None
