"""The three nodes that parsed JSON from text, on structured outputs: the optimization
loop's reason node, the mission decomposer and the pipeline architect node. Each calls
chat_json when the client has it, turns the schema's reply into the shape it used before,
and falls back as before when the call fails.
"""

from typing import Any

import pytest

import embodied_ai_architect.llm.client as llm_client_mod
from embodied_ai_architect.graphs.nodes.architect import (
    SUGGESTIONS_SCHEMA,
    _suggestions_from_schema,
    create_architect_node,
)
from embodied_ai_architect.graphs.optimization_loop import (
    REASONING_SCHEMA,
    _reason_with_llm,
    _reasoning_from_schema,
    reason_node,
)
from embodied_ai_architect.research.decomposer import (
    DECOMPOSITION_SCHEMA,
    MissionDecomposer,
    _drop_nulls,
)
from embodied_ai_architect.research.models import OperatorType


class _JsonClient:
    """A client with chat_json, like LLMClient: returns canned data or raises."""

    def __init__(self, result: Any = None, *a, **kw):
        self._result = result
        self.calls: list[dict[str, Any]] = []

    def chat(self, *a, **kw):  # pragma: no cover - must not run
        raise AssertionError("chat() called where chat_json() should be")

    def chat_json(self, messages, schema, system=None):
        self.calls.append({"messages": messages, "schema": schema, "system": system})
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


# ---------------------------------------------------------------------------
# Reason node
# ---------------------------------------------------------------------------

_DESIGNS = [
    {"objectives": {"capability_per_watt": 0.3, "power_watts": 5.0}, "design_params": {"a": 1}},
    {"objectives": {"capability_per_watt": 0.2, "power_watts": 3.0}, "design_params": {"a": 2}},
]


def _reason_state(**extra) -> dict:
    state = {
        "mission_description": "Drone perception",
        "platform": "drone",
        "iteration": 0,
        "converged": False,
        "hypervolume_history": [1.0, 1.5],
        "pareto_front": list(_DESIGNS),
        "knee_point": None,
        "llm_available": True,
        "research_docs_used": [],
    }
    state.update(extra)
    return state


def _reasoning(decision="recommend", index=None, **refinements) -> dict:
    ref = {
        "tighten_constraints": [],
        "loosen_constraints": [],
        "narrow_variables": [],
        "reason": None,
    }
    ref.update(refinements)
    return {
        "decision": decision,
        "analysis": "looked at it",
        "selected_design_index": index,
        "refinements": ref,
        "research_citations": ["papers/a.md"],
    }


def _patch_client(monkeypatch, reply) -> list[_JsonClient]:
    """Make LLMClient() in the reason node build a _JsonClient that answers `reply`."""
    made: list[_JsonClient] = []

    class _Client(_JsonClient):
        def __init__(self, *a, **kw):
            super().__init__(reply)
            made.append(self)

    monkeypatch.setattr(llm_client_mod, "LLMClient", _Client)
    return made


def test_reasoning_from_schema_rebuilds_maps_and_design():
    data = _reasoning(
        "iterate",
        1,
        tighten_constraints=[{"name": "max_power_watts", "value": 4.0}],
        narrow_variables=[{"name": "clock_mhz", "lower": 500, "upper": 900}],
        reason="power is loose",
    )
    out = _reasoning_from_schema(data, _DESIGNS)
    assert out["selected_design"] is _DESIGNS[1]
    assert out["refinements"] == {
        "tighten_constraints": {"max_power_watts": 4.0},
        "narrow_variables": {"clock_mhz": {"lower": 500, "upper": 900}},
        "reason": "power is loose",
    }


@pytest.mark.parametrize("index", [None, 7, -1])
def test_reasoning_index_out_of_range_selects_nothing(index):
    assert _reasoning_from_schema(_reasoning(index=index), _DESIGNS)["selected_design"] is None


def test_reason_node_iterates_from_structured_reply(monkeypatch):
    reply = _reasoning("iterate", tighten_constraints=[{"name": "max_power_watts", "value": 4.0}])
    made = _patch_client(monkeypatch, reply)
    result = _reason_with_llm(_reason_state())
    assert made[0].calls[0]["schema"] is REASONING_SCHEMA
    assert result["should_iterate"] is True
    assert result["refinements"] == {"tighten_constraints": {"max_power_watts": 4.0}}


def test_reason_node_recommends_the_indexed_design(monkeypatch):
    _patch_client(monkeypatch, _reasoning("recommend", 1))
    result = _reason_with_llm(_reason_state())
    assert result["recommendation"] == _DESIGNS[1]


def test_reason_node_falls_back_when_structured_call_fails(monkeypatch, caplog):
    _patch_client(monkeypatch, llm_client_mod.LLMOutputError("refusal"))
    result = reason_node(_reason_state())
    assert "LLM reasoning failed" in caplog.text
    assert "should_iterate" in result


# ---------------------------------------------------------------------------
# Mission decomposer
# ---------------------------------------------------------------------------


def _decomposition() -> dict:
    return {
        "platform": "drone",
        "mission_type": "navigation",
        "environment": "gps-denied",
        "sub_capabilities": [
            {
                "name": "obstacle_detection",
                "description": "see obstacles",
                "required": True,
                "latency_budget_ms": 20.0,
                "accuracy_requirement": None,
                "rate_hz": None,
                "depends_on": [],
            }
        ],
        "operators": [
            {
                "name": "yolo",
                "operator_type": "detection",
                "model_family": "yolov8",
                "model_variant": None,
                "estimated_gflops": 8.0,
                "latency_budget_ms": 20.0,
                "rate_hz": 30.0,
                "input_resolution": None,
                "quantization": "int8",
                "capability": "obstacle_detection",
                "notes": "",
            }
        ],
        "edges": [{"source": "camera", "target": "yolo", "data_type": "tensor"}],
        "constraints": [
            {"name": "power_watts", "value": 5.0, "constraint_type": "upper", "unit": "W"}
        ],
        "total_latency_budget_ms": 33.0,
        "total_estimated_gflops": None,
        "workload_type": "detection",
        "quantization_dtype": "int8",
        "rationale": "because",
    }


def test_decomposition_schema_lists_every_operator_type():
    ops = DECOMPOSITION_SCHEMA["properties"]["operators"]["items"]["properties"]
    assert ops["operator_type"]["enum"] == [t.value for t in OperatorType]


def test_drop_nulls_removes_nulls_one_level_down():
    out = _drop_nulls({"a": None, "b": [{"x": None, "y": 1}, "s"], "c": 2})
    assert out == {"b": [{"y": 1}, "s"], "c": 2}


def test_decomposer_uses_structured_reply():
    client = _JsonClient(_decomposition())
    plan = MissionDecomposer(llm_client=client)._decompose_with_llm("GPS-denied drone", "", [])
    assert client.calls[0]["schema"] is DECOMPOSITION_SCHEMA
    assert plan.platform == "drone"
    (op,) = plan.operator_graph.operators
    assert op.operator_type is OperatorType.DETECTION and op.model_variant is None
    # a null total is computed from the operators
    assert plan.operator_graph.total_estimated_gflops == pytest.approx(8.0)
    assert plan.design_space.quantization_dtype == "int8"


def test_decomposer_falls_back_to_heuristic_on_error():
    client = _JsonClient(llm_client_mod.LLMOutputError("refusal"))
    plan = MissionDecomposer(llm_client=client)._decompose_with_llm("drone perception", "", [])
    assert plan.operator_graph.operators  # the heuristic plan


# ---------------------------------------------------------------------------
# Pipeline architect node
# ---------------------------------------------------------------------------


def _suggestions(variant=None, skip=(), configs=()) -> dict:
    return {
        "reasoning": "detect dominates",
        "changes": {
            "yolo_variant": variant,
            "skip_stages": list(skip),
            "operator_configs": [{"operator": op, "key": k, "value": v} for op, k, v in configs],
        },
    }


def _over_budget_state() -> dict:
    return {
        "timing": {"detect": 80.0, "track": 40.0},
        "latency_budget_ms": 50.0,
        "enabled_stages": ["detect", "track", "trajectory"],
        "operator_configs": {"detect": {"conf_threshold": 0.25, "iou": 0.5}},
        "next_stage": "complete",
    }


def test_suggestions_from_schema_groups_configs_per_operator():
    out = _suggestions_from_schema(
        _suggestions(configs=[("detect", "conf_threshold", 0.5), ("detect", "max_det", 50)])
    )
    assert out == {
        "reasoning": "detect dominates",
        "changes": {"operator_configs": {"detect": {"conf_threshold": 0.5, "max_det": 50}}},
    }


def test_suggestions_keep_numeric_array_settings():
    # preprocess output_size is a [w, h] pair (ImagePreprocessor takes a tuple)
    out = _suggestions_from_schema(
        _suggestions(configs=[("preprocess", "output_size", [320, 320])])
    )
    assert out["changes"]["operator_configs"] == {"preprocess": {"output_size": [320, 320]}}
    value = SUGGESTIONS_SCHEMA["properties"]["changes"]["properties"]["operator_configs"]
    value = value["items"]["properties"]["value"]
    assert {"type": "array", "items": {"type": "number"}} in value["anyOf"]


def test_architect_node_applies_structured_suggestions():
    client = _JsonClient(_suggestions("n", ["trajectory"], [("detect", "conf_threshold", 0.5)]))
    out = create_architect_node(client, enabled=True)(_over_budget_state())
    call = client.calls[0]
    assert call["schema"] is SUGGESTIONS_SCHEMA
    assert all(m["role"] != "system" for m in call["messages"])
    assert call["system"]
    assert out["enabled_stages"] == ["detect", "track"]
    assert out["operator_configs"]["detect"] == {"conf_threshold": 0.5, "iou": 0.5}
    assert out["_suggested_yolo_variant"] == "n"
    assert out["_architect_reasoning"] == "detect dominates"


def test_architect_node_reports_a_failed_structured_call():
    client = _JsonClient(llm_client_mod.LLMOutputError("refusal"))
    out = create_architect_node(client, enabled=True)(_over_budget_state())
    assert "refusal" in out["_architect_error"]
    assert out["next_stage"] == "complete"
