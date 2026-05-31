"""
LangGraph workflow: assembles agent nodes into a directed graph.

Flow:
  orchestrator → researcher → analyst → writer → END
  (with safety_check gating each transition)
"""
import logging
from typing import Optional

from langgraph.graph import END, StateGraph

from agents.agents import (
    analyst_node,
    orchestrator_node,
    researcher_node,
    safety_check,
    writer_node,
)
from graph.state import AgentState, initial_state

logger = logging.getLogger(__name__)


def build_workflow() -> StateGraph:
    """
    Build and compile the multi-agent workflow graph.

    Graph structure:
      ┌──────────────┐
      │ orchestrator │  → decomposes task into subtasks
      └──────┬───────┘
             │
      ┌──────▼───────┐
      │  researcher  │  → gathers information via web_search
      └──────┬───────┘
             │
      ┌──────▼───────┐
      │   analyst    │  → synthesizes findings, optional code execution
      └──────┬───────┘
             │
      ┌──────▼───────┐
      │    writer    │  → produces final Markdown report
      └──────┬───────┘
             │
            END

    Each edge passes through safety_check() which:
    - Enforces max_iterations limit
    - Routes to END on completion or error
    - Prevents infinite loops
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("researcher",   researcher_node)
    workflow.add_node("analyst",      analyst_node)
    workflow.add_node("writer",       writer_node)

    # Entry point
    workflow.set_entry_point("orchestrator")

    # Conditional edges — each routed through safety_check
    for source, default_target in [
        ("orchestrator", "researcher"),
        ("researcher",   "analyst"),
        ("analyst",      "writer"),
        ("writer",       END),
    ]:
        workflow.add_conditional_edges(
            source,
            safety_check,
            {default_target: default_target, "END": END},
        )

    return workflow.compile()


async def run_pipeline(task: str, max_iterations: int = 10) -> dict:
    """
    Run the full multi-agent pipeline for a given task.

    Returns:
        dict with keys: final_report, status, iterations, research_results
    """
    graph = build_workflow()
    state = initial_state(task=task, max_iterations=max_iterations)

    logger.info(f"Starting multi-agent pipeline: {task[:80]}")

    final_state = await graph.ainvoke(state)

    return {
        "task":             final_state["task"],
        "final_report":     final_state.get("final_report", "No report generated"),
        "status":           final_state.get("status", "unknown"),
        "iterations":       final_state.get("iteration", 0),
        "subtasks":         final_state.get("subtasks", []),
        "completed_tasks":  final_state.get("completed_tasks", []),
        "research_count":   len(final_state.get("research_results", [])),
    }
