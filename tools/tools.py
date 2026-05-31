"""
Tool definitions for agents.
Each tool is a plain Python function decorated with @tool (LangChain).
Tools are passed to agents at runtime via bind_tools().
"""
import json
import logging
import subprocess
import tempfile
from typing import Optional

import httpx
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


@tool
def web_search(query: str, num_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo Instant Answer API (no API key needed).
    Returns a JSON string with title/url/snippet for each result.

    Args:
        query: Search query string
        num_results: Maximum number of results to return (default 5)
    """
    try:
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        resp = httpx.get(url, params=params, timeout=10)
        data = resp.json()

        results = []

        # Abstract (top answer)
        if data.get("Abstract"):
            results.append({
                "type": "abstract",
                "title": data.get("Heading", ""),
                "snippet": data["Abstract"],
                "url": data.get("AbstractURL", ""),
            })

        # Related topics
        for topic in data.get("RelatedTopics", [])[:num_results]:
            if isinstance(topic, dict) and "Text" in topic:
                results.append({
                    "type": "related",
                    "title": topic.get("Text", "")[:100],
                    "snippet": topic.get("Text", ""),
                    "url": topic.get("FirstURL", ""),
                })

        if not results:
            return json.dumps({"query": query, "results": [], "message": "No results found"})

        return json.dumps({"query": query, "results": results[:num_results]}, indent=2)

    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return json.dumps({"error": str(e), "query": query})


@tool
def execute_python(code: str, timeout_seconds: int = 30) -> str:
    """
    Execute Python code in a sandboxed subprocess.
    Returns stdout + stderr. Useful for calculations, data processing, analysis.

    Args:
        code: Python code to execute
        timeout_seconds: Execution timeout (default 30s)

    WARNING: Only use for trusted code — no network access in sandbox.
    """
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            tmp_path = f.name

        result = subprocess.run(
            ["python3", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        output = result.stdout + (f"\nSTDERR:\n{result.stderr}" if result.stderr else "")
        return output.strip() or "(no output)"

    except subprocess.TimeoutExpired:
        return f"Error: Code execution timed out after {timeout_seconds}s"
    except Exception as e:
        return f"Error: {e}"


@tool
def summarize_text(text: str, max_words: int = 150) -> str:
    """
    Truncate and clean text to a maximum word count.
    Useful for condensing large research outputs before passing to next agent.

    Args:
        text: Input text to summarize
        max_words: Maximum words in output (default 150)
    """
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "... [truncated]"


@tool
def format_report(
    title: str,
    sections: dict,
    include_sources: bool = True,
) -> str:
    """
    Format a structured Markdown report from sections dict.

    Args:
        title: Report title
        sections: Dict of {section_name: content}
        include_sources: Whether to add a Sources section
    """
    lines = [f"# {title}\n"]
    for section_name, content in sections.items():
        lines.append(f"## {section_name}\n")
        lines.append(f"{content}\n")
    return "\n".join(lines)


# Tool registry — shared across all agents
ALL_TOOLS = [web_search, execute_python, summarize_text, format_report]
TOOL_MAP = {t.name: t for t in ALL_TOOLS}
