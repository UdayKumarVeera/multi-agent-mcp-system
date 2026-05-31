"""
Shared state schema for the LangGraph multi-agent workflow.
All agents read from and write to this typed state object.
"""
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Immutable shared state passed through the agent graph.

    Design: Each field is append-only (using Annotated reducers) so we
    never overwrite — we accumulate. This gives full run traceability.
    """
    # Conversation messages (accumulated across all agents)
    messages: Annotated[list, add_messages]

    # Task management
    task:           str                  # Original user task
    subtasks:       list[str]            # Tasks broken down by planner
    completed_tasks: list[str]           # Tasks finished so far

    # Research outputs
    research_results: list[dict]         # Web search findings
    analysis_result:  Optional[str]      # Analyst's synthesis

    # Execution metadata
    current_agent:  str                  # Which agent is running now
    iteration:      int                  # Loop counter (prevent infinite loops)
    max_iterations: int                  # Safety limit

    # Final output
    final_report:   Optional[str]        # Writer's final deliverable
    error:          Optional[str]        # Last error message (if any)
    status:         str                  # "running" | "complete" | "failed"


def initial_state(task: str, max_iterations: int = 10) -> AgentState:
    """Factory for a clean initial state."""
    return AgentState(
        messages=[],
        task=task,
        subtasks=[],
        completed_tasks=[],
        research_results=[],
        analysis_result=None,
        current_agent="orchestrator",
        iteration=0,
        max_iterations=max_iterations,
        final_report=None,
        error=None,
        status="running",
    )
