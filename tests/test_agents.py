"""
Tests for multi-agent system components.
Uses mocked LLM to avoid real API calls.
"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import AIMessage

from graph.state import AgentState, initial_state


def test_initial_state_factory():
    state = initial_state("Test task", max_iterations=5)
    assert state["task"] == "Test task"
    assert state["max_iterations"] == 5
    assert state["iteration"] == 0
    assert state["status"] == "running"
    assert state["subtasks"] == []
    assert state["current_agent"] == "orchestrator"


def test_safety_check_routes_correctly():
    from agents.agents import safety_check

    # Normal flow
    state = initial_state("task")
    state["current_agent"] = "orchestrator"
    assert safety_check(state) == "researcher"

    state["current_agent"] = "researcher"
    assert safety_check(state) == "analyst"

    state["current_agent"] = "analyst"
    assert safety_check(state) == "writer"


def test_safety_check_ends_on_complete():
    from agents.agents import safety_check
    state = initial_state("task")
    state["status"] = "complete"
    assert safety_check(state) == "END"


def test_safety_check_ends_on_max_iterations():
    from agents.agents import safety_check
    state = initial_state("task", max_iterations=3)
    state["iteration"] = 3
    assert safety_check(state) == "END"


def test_safety_check_ends_on_error():
    from agents.agents import safety_check
    state = initial_state("task")
    state["error"] = "Something went wrong"
    assert safety_check(state) == "END"


@patch("agents.agents.build_llm")
def test_orchestrator_node(mock_llm_factory):
    from agents.agents import orchestrator_node

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(
        content='["Research topic A", "Analyze findings", "Write report"]'
    )
    mock_llm_factory.return_value = mock_llm

    state = initial_state("Research AI trends")
    result = orchestrator_node(state)

    assert len(result["subtasks"]) == 3
    assert result["current_agent"] == "researcher"
    assert result["iteration"] == 1


@patch("agents.agents.build_llm")
def test_orchestrator_handles_invalid_json(mock_llm_factory):
    from agents.agents import orchestrator_node

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Not valid JSON at all")
    mock_llm_factory.return_value = mock_llm

    state = initial_state("Some task")
    result = orchestrator_node(state)

    # Should fall back to single-item list
    assert isinstance(result["subtasks"], list)
    assert len(result["subtasks"]) >= 1


def test_tool_web_search_returns_json():
    from tools.tools import web_search
    result = web_search.invoke({"query": "Python programming language"})
    data = json.loads(result)
    assert "query" in data
    assert isinstance(data.get("results", []), list)


def test_tool_execute_python_basic():
    from tools.tools import execute_python
    result = execute_python.invoke({"code": "print(2 + 2)"})
    assert "4" in result


def test_tool_execute_python_timeout():
    from tools.tools import execute_python
    result = execute_python.invoke({
        "code": "import time; time.sleep(100)",
        "timeout_seconds": 1
    })
    assert "timed out" in result.lower()


def test_workflow_build():
    """Graph should compile without errors."""
    from graph.workflow import build_workflow
    graph = build_workflow()
    assert graph is not None
