"""The JSON-producing LLM nodes on structured outputs: the critic, the planner, the
codebase analyzer, the optimization loop's reason node, the mission decomposer and the
pipeline architect node. Each uses LLMClient.chat_json when the client has it, falls back as
before when it fails, and keeps the text-parsing path for clients without it.
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from embodied_ai_architect.codebase.analyzer import (
    BUILD_CONFIG_SCHEMA,
    ENTRY_POINTS_SCHEMA,
    KERNELS_SCHEMA,
    CodeAnalyzer,
)
from embodied_ai_architect.graphs.design_state import DeltaKind, MetricAxis
from embodied_ai_architect.graphs.nodes.architect import SUGGESTIONS_SCHEMA
from embodied_ai_architect.graphs.optimization_loop import REASONING_SCHEMA
from embodied_ai_architect.graphs.loop_agents import (
    CRITIC_VERDICT_SCHEMA,
    Critic,
    _normalize_change,
)
from embodied_ai_architect.graphs.planner import (
    PLAN_SCHEMA,
    PlannerNode,
    default_plan,
)
from embodied_ai_architect.graphs.soc_state import DesignConstraints, create_initial_soc_state
from embodied_ai_architect.llm.client import LLMOutputError, supports_structured_outputs
from embodied_ai_architect.research.decomposer import DECOMPOSITION_SCHEMA

SCHEMAS = {
    "critic": CRITIC_VERDICT_SCHEMA,
    "plan": PLAN_SCHEMA,
    "build": BUILD_CONFIG_SCHEMA,
    "entry": ENTRY_POINTS_SCHEMA,
    "kernels": KERNELS_SCHEMA,
    "reasoning": REASONING_SCHEMA,
    "decomposition": DECOMPOSITION_SCHEMA,
    "suggestions": SUGGESTIONS_SCHEMA,
}


class _JsonClient:
    """A client with chat_json, like LLMClient: returns canned data or raises."""

    def __init__(self, result: Any):
        self._result = result
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, tools=None, system=None):  # pragma: no cover - must not run
        raise AssertionError("chat() called where chat_json() should be")

    def chat_json(self, messages, schema, system=None):
        self.calls.append({"messages": messages, "schema": schema, "system": system})
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


# ---------------------------------------------------------------------------
# The schemas follow the structured-output rules
# ---------------------------------------------------------------------------


def _objects(node: Any):
    if isinstance(node, dict):
        if node.get("type") == "object" or (
            isinstance(node.get("type"), list) and "object" in node["type"]
        ):
            yield node
        for v in node.values():
            yield from _objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _objects(v)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_objects_are_closed_and_fully_required(name):
    objs = list(_objects(SCHEMAS[name]))
    assert objs
    for obj in objs:
        assert obj.get("additionalProperties") is False
        assert sorted(obj.get("required", [])) == sorted(obj.get("properties", {}))


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_avoids_unsupported_keywords(name):
    text = repr(SCHEMAS[name])
    for word in ("oneOf", "'not'", "minimum", "maximum", "nullable", "minLength"):
        assert word not in text


def _typed_enums(node: Any):
    if isinstance(node, dict):
        if "enum" in node and "type" in node:
            yield node
        for v in node.values():
            yield from _typed_enums(v)
    elif isinstance(node, list):
        for v in node:
            yield from _typed_enums(v)


_JSON_TYPE = {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null"}


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_enum_values_match_their_type(name):
    # The API rejects an enum value whose type is not the declared one: a null in the enum
    # of a ["string", "null"] type is refused (400), so a nullable enum uses anyOf.
    for node in _typed_enums(SCHEMAS[name]):
        declared = node["type"] if isinstance(node["type"], list) else [node["type"]]
        for value in node["enum"]:
            assert _JSON_TYPE[type(value)] in declared, (name, value, declared)
            assert value is not None, (name, "null in an enum; use anyOf")


def test_capability_check_ignores_bare_mocks():
    assert supports_structured_outputs(_JsonClient({})) is True
    assert supports_structured_outputs(MagicMock()) is False


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------


def _null_change(**set_keys):
    change = dict.fromkeys(
        ("value", "bounds", "categories", "variable_json", "to", "from", "reason")
    )
    change.update(set_keys)
    return change


def _delta(kind, target, change, issue=0):
    return {
        "kind": kind,
        "target": target,
        "change": change,
        "rationale": "r",
        "addresses_issue": issue,
        "research_refs": [],
    }


def _state():
    return {
        "mission_description": "Drone perception within 5W",
        "iteration": 1,
        "ppa_metrics": {"verdicts": {"power_watts": "FAIL"}, "power_watts": 6.0},
        "constraints": {"max_power_watts": 5.0},
    }


def test_critic_reads_schema_shaped_verdict():
    data = {
        "converged": False,
        "diminishing_returns": False,
        "analysis": "power bound",
        "research_citations": [],
        "issues": [
            {
                "metric": "power",
                "level": "system",
                "component": None,
                "severity": "high",
                "summary": "6 W over a 5 W budget",
                "observed_value": 6.0,
                "target_value": 5.0,
                "contribution_pct": None,
            }
        ],
        "deltas": [
            _delta("variable_bound_change", "clock_mhz", _null_change(bounds=[200, 600])),
            _delta("remove_variable", "num_dsp", _null_change(reason="unused")),
            _delta(
                "add_variable",
                "sparsity",
                _null_change(variable_json='{"name": "sparsity", "bounds": [0, 0.5]}'),
            ),
            _delta("constraint_relaxation", "max_power_watts", _null_change(to=5.5, **{"from": 5})),
            _delta("design_space_edit", "precision", _null_change(value="int8")),
        ],
    }
    client = _JsonClient(data)
    v = Critic(llm_available=True, llm_client=client).review(_state())

    assert v.source == "llm"
    assert client.calls[0]["schema"] is CRITIC_VERDICT_SCHEMA
    assert v.issues[0].metric == MetricAxis.POWER
    changes = {d.kind: d.change for d in v.deltas}
    assert len(v.deltas) == 5  # every delta passed its per-kind payload check
    assert changes[DeltaKind.VARIABLE_BOUND_CHANGE] == {"bounds": [200, 600]}
    assert changes[DeltaKind.REMOVE_VARIABLE] == {}
    assert changes[DeltaKind.ADD_VARIABLE] == {"variable": {"name": "sparsity", "bounds": [0, 0.5]}}
    assert changes[DeltaKind.CONSTRAINT_RELAXATION] == {"to": 5.5, "from": 5}
    assert changes[DeltaKind.DESIGN_SPACE_EDIT] == {"value": "int8"}
    assert all(d.addresses_issue_ids == [v.issues[0].id] for d in v.deltas)


def test_critic_falls_back_when_structured_call_fails():
    client = _JsonClient(LLMOutputError("max_tokens"))
    v = Critic(llm_available=True, llm_client=client).review(_state())
    assert v.source == "heuristic_fallback"
    assert "max_tokens" in v.fallback_reason


def test_normalize_change_keeps_per_kind_payloads():
    assert _normalize_change("specialist_retask", {"reason": "x", "extra": 1}) == {
        "reason": "x",
        "extra": 1,
    }
    assert _normalize_change("design_space_edit", _null_change()) == {"value": None}
    assert _normalize_change("constraint_relaxation", _null_change(**{"from": 5})) == {
        "to": None,
        "from": 5,
    }


def test_critic_keeps_relaxation_to_null():
    data = {
        "converged": False,
        "diminishing_returns": False,
        "analysis": "",
        "research_citations": [],
        "issues": [],
        "deltas": [
            _delta("constraint_relaxation", "max_cost_usd", _null_change(**{"from": 30}), None)
        ],
    }
    v = Critic(llm_available=True, llm_client=_JsonClient(data)).review(_state())
    assert [d.change for d in v.deltas] == [{"to": None, "from": 30}]
    assert _normalize_change("remove_variable", {"reason": "x"}) == {}
    assert _normalize_change("add_variable", None) == {}


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


@pytest.fixture()
def drone_state():
    return create_initial_soc_state(
        goal="Delivery drone SoC: <5W, <50ms",
        constraints=DesignConstraints(max_power_watts=5.0, max_latency_ms=50.0),
        use_case="delivery_drone",
        platform="drone",
    )


def _agents(updates):
    return [t["agent"] for t in updates["task_graph"]["nodes"].values()]


def test_planner_uses_structured_plan(drone_state):
    plan = {
        "tasks": [
            {
                "id": "t1",
                "name": "Analyze workload",
                "agent": "workload_analyzer",
                "dependencies": [],
                "preconditions": [],
                "postconditions": [],
            },
            {
                "id": "t2",
                "name": "Hardware",
                "agent": "hw_explorer",
                "dependencies": ["t1"],
                "preconditions": [],
                "postconditions": [],
            },
        ]
    }
    client = _JsonClient(plan)
    updates = PlannerNode(llm=client)(drone_state)
    assert client.calls[0]["schema"] is PLAN_SCHEMA
    assert _agents(updates) == ["workload_analyzer", "hw_explorer"]
    assert "fallback_reason" not in updates["history"][-1]["data"]


def test_planner_falls_back_on_llm_error(drone_state):
    client = _JsonClient(LLMOutputError("refusal"))
    updates = PlannerNode(llm=client)(drone_state)
    assert sorted(_agents(updates)) == sorted(t["agent"] for t in default_plan())
    assert "refusal" in updates["history"][-1]["data"]["fallback_reason"]


def test_default_plan_copies_and_fast_moo():
    plan = default_plan()
    plan[0]["name"] = "changed"
    assert default_plan()[0]["name"] != "changed"
    assert all("metadata" not in t for t in default_plan())
    fast = [t for t in default_plan(fast_moo=True) if t["agent"] == "moo_explorer"]
    assert fast[0]["metadata"] == {"fast_mode": True}


# ---------------------------------------------------------------------------
# Codebase analyzer
# ---------------------------------------------------------------------------


def test_analyzer_pass_uses_schema_and_default_on_error():
    ok = CodeAnalyzer(_JsonClient({"kernels": [{"name": "k"}]}))
    assert ok._llm_json("p", KERNELS_SCHEMA, default=[]) == {"kernels": [{"name": "k"}]}

    failing = CodeAnalyzer(_JsonClient(RuntimeError("api down")))
    assert failing._llm_json("p", BUILD_CONFIG_SCHEMA, default={"d": 1}) == {"d": 1}


def test_analyzer_runs_end_to_end_on_structured_outputs():
    fixtures = Path(__file__).parent / "fixtures" / "sample_projects" / "cpp_drone"
    if not fixtures.exists():
        pytest.skip("cpp_drone fixture missing")

    class _PassClient(_JsonClient):
        def chat_json(self, messages, schema, system=None):
            self.calls.append({"schema": schema})
            if schema is BUILD_CONFIG_SCHEMA:
                return {
                    "build_system": "cmake",
                    "dependencies": ["opencv"],
                    "project_type": "embedded_app",
                    "key_frameworks": ["opencv"],
                }
            if schema is ENTRY_POINTS_SCHEMA:
                return {
                    "pipeline_stages": [],
                    "execution_model": "sequential",
                    "main_loop_frequency_hz": 30,
                }
            return {"kernels": []}

        def chat(self, messages, tools=None, system=None):
            return type("R", (), {"text": "A drone app."})()

    from embodied_ai_architect.codebase.scanner import CodebaseScanner

    client = _PassClient(None)
    scan = CodebaseScanner().scan(fixtures)
    result = CodeAnalyzer(client).analyze(scan, fixtures)
    # All three JSON passes went through structured outputs, each with its own schema.
    assert [c["schema"] for c in client.calls] == [
        BUILD_CONFIG_SCHEMA,
        ENTRY_POINTS_SCHEMA,
        KERNELS_SCHEMA,
    ]
    assert result is not None
