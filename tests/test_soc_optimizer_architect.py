"""The soc_optimizer experiment's architect node on Claude Sonnet 5.6 responses (#254).

With thinking always on, a response's content is a list of blocks, and a response
can stop at max_tokens before any text.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "langgraph"))

from soc_optimizer.nodes.architect import create_architect_node, response_text  # noqa: E402
from soc_optimizer.state import ActionType  # noqa: E402

RTL = "module m(input a, output b); assign b = a; endmodule"
NEW_RTL = "module m(input a, output b); assign b = ~a; endmodule"


class _Resp:
    def __init__(self, content, stop_reason="end_turn"):
        self.content = content
        self.response_metadata = {"stop_reason": stop_reason}


class _Client:
    def __init__(self, resp):
        self._resp = resp

    def invoke(self, messages):
        return self._resp


def _state():
    return {
        "rtl_code": RTL,
        "baseline_metrics": {"area_cells": 10},
        "current_metrics": {},
        "constraints": {},
        "history": [],
        "iteration": 1,
    }


def test_response_text_joins_text_blocks_only():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    assert response_text(_Resp(blocks)) == "ab"
    assert response_text(_Resp("plain")) == "plain"


def test_architect_reads_rtl_from_thinking_response():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": f"```verilog\n{NEW_RTL}\n```"},
    ]
    out = create_architect_node(_Client(_Resp(blocks)))(_state())
    assert out["next_action"] == ActionType.LINT.value
    assert out["rtl_code"] == NEW_RTL


def test_architect_reports_truncation():
    blocks = [{"type": "thinking", "thinking": "", "signature": "s"}]
    out = create_architect_node(_Client(_Resp(blocks, "max_tokens")))(_state())
    assert out["next_action"] == ActionType.ABORT.value
    assert "truncated" in out["last_error"]


def test_architect_abort_ends_the_graph(tmp_path):
    from soc_optimizer.graph import build_soc_optimizer_graph

    graph = build_soc_optimizer_graph(tmp_path, llm_client=None, mock_mode=True).get_graph()
    targets = {e.target for e in graph.edges if e.source == "architect"}
    assert targets == {"linter", "__end__"}
