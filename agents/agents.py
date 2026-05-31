"""
Agent node implementations.
Each agent is a function that takes AgentState and returns a state patch.

Agent roles:
  orchestrator  — Decomposes task into subtasks, routes to specialists
  researcher    — Uses web_search to gather information
  analyst       — Synthesizes research into insights
  writer        — Produces the final structured report
"""
import json
import logging
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from graph.state import AgentState
from tools.tools import ALL_TOOLS, TOOL_MAP, execute_python, web_search

logger = logging.getLogger(__name__)


def build_llm(model: str = "claude-sonnet-4-20250514", temperature: float = 0):
    return ChatAnthropic(model=model, temperature=temperature, max_tokens=4096)


# ── Orchestrator ──────────────────────────────────────────────────────────────

def orchestrator_node(state: AgentState) -> dict:
    """
    Decomposes the user task into ordered subtasks.
    Acts as the planning brain of the system.
    """
    logger.info(f"[ORCHESTRATOR] Planning task: {state['task'][:80]}...")

    llm = build_llm()
    prompt = f"""You are a task orchestrator. Break down the following task into 3-5 concrete subtasks.

Task: {state['task']}

Return ONLY a JSON array of subtask strings, nothing else.
Example: ["Research X", "Analyze Y", "Summarize findings", "Write final report"]"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        # Extract JSON from response
        content = response.content.strip()
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()
        subtasks = json.loads(content)
        if not isinstance(subtasks, list):
            subtasks = [state["task"]]
    except Exception:
        subtasks = [state["task"]]

    logger.info(f"[ORCHESTRATOR] Subtasks: {subtasks}")
    return {
        "subtasks": subtasks,
        "current_agent": "researcher",
        "iteration": state["iteration"] + 1,
        "messages": [AIMessage(content=f"Orchestrator: Decomposed into {len(subtasks)} subtasks.")],
    }


# ── Researcher ────────────────────────────────────────────────────────────────

def researcher_node(state: AgentState) -> dict:
    """
    Uses web_search tool to gather information for each subtask.
    Stores structured findings in research_results.
    """
    logger.info("[RESEARCHER] Gathering research...")

    llm = build_llm().bind_tools([web_search])

    research_findings = []
    subtasks_to_research = [t for t in state["subtasks"]
                             if not any(t in c for c in state["completed_tasks"])]

    for subtask in subtasks_to_research[:3]:  # Cap at 3 searches per run
        messages = [
            SystemMessage(content="You are a research specialist. Use web_search to find relevant information. Be thorough."),
            HumanMessage(content=f"Research this subtask: {subtask}\nOverall task context: {state['task']}"),
        ]
        response = llm.invoke(messages)

        # Execute any tool calls
        findings = {"subtask": subtask, "results": []}
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] == "web_search":
                    raw = web_search.invoke(tool_call["args"])
                    try:
                        findings["results"].append(json.loads(raw))
                    except Exception:
                        findings["results"].append({"raw": raw})

        research_findings.append(findings)

    logger.info(f"[RESEARCHER] Gathered {len(research_findings)} research sets")
    return {
        "research_results": state["research_results"] + research_findings,
        "current_agent": "analyst",
        "iteration": state["iteration"] + 1,
        "messages": [AIMessage(content=f"Researcher: Completed {len(research_findings)} research queries.")],
    }


# ── Analyst ───────────────────────────────────────────────────────────────────

def analyst_node(state: AgentState) -> dict:
    """
    Synthesizes research results into structured insights.
    Can use execute_python for numerical analysis.
    """
    logger.info("[ANALYST] Synthesizing research...")

    llm = build_llm().bind_tools([execute_python])

    research_summary = json.dumps(state["research_results"], indent=2)[:6000]  # Token guard

    messages = [
        SystemMessage(content="""You are a data analyst. Synthesize research findings into clear, 
structured insights. Use execute_python if numerical analysis would help. 
Be factual, concise, and organized."""),
        HumanMessage(content=f"""Task: {state['task']}

Research Findings:
{research_summary}

Subtasks to address: {state['subtasks']}

Provide a structured analysis covering key findings, patterns, and insights."""),
    ]

    response = llm.invoke(messages)
    analysis = response.content

    # Execute any Python analysis tools called
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "execute_python":
                py_result = execute_python.invoke(tc["args"])
                analysis += f"\n\nCode Output:\n```\n{py_result}\n```"

    logger.info(f"[ANALYST] Analysis complete ({len(analysis)} chars)")
    return {
        "analysis_result": analysis,
        "current_agent": "writer",
        "iteration": state["iteration"] + 1,
        "messages": [AIMessage(content="Analyst: Synthesis complete.")],
    }


# ── Writer ────────────────────────────────────────────────────────────────────

def writer_node(state: AgentState) -> dict:
    """
    Produces the final structured Markdown report.
    """
    logger.info("[WRITER] Generating final report...")

    llm = build_llm(temperature=0.3)  # Slightly creative for prose

    messages = [
        SystemMessage(content="""You are a professional technical writer. 
Produce a clear, well-structured Markdown report. Include:
- Executive summary
- Key findings (use bullet points)
- Detailed analysis
- Recommendations or conclusions
- Sources (if available)"""),
        HumanMessage(content=f"""Task: {state['task']}

Analysis from research:
{state.get('analysis_result', 'No analysis available')}

Write a comprehensive final report in Markdown."""),
    ]

    response = llm.invoke(messages)
    report = response.content

    logger.info(f"[WRITER] Report complete ({len(report)} chars)")
    return {
        "final_report": report,
        "status": "complete",
        "current_agent": "done",
        "iteration": state["iteration"] + 1,
        "completed_tasks": state["subtasks"],
        "messages": [AIMessage(content="Writer: Final report generated.")],
    }


# ── Guard / Error Handler ─────────────────────────────────────────────────────

def safety_check(state: AgentState) -> str:
    """
    Routing function for the graph's conditional edge.
    Returns the next node name or 'END'.
    """
    if state["status"] == "complete":
        return "END"
    if state.get("error"):
        return "END"
    if state["iteration"] >= state["max_iterations"]:
        logger.warning(f"Max iterations ({state['max_iterations']}) reached")
        return "END"

    agent_route = {
        "orchestrator": "researcher",
        "researcher":   "analyst",
        "analyst":      "writer",
        "writer":       "END",
        "done":         "END",
    }
    return agent_route.get(state["current_agent"], "END")
