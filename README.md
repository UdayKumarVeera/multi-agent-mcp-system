# multi-agent-mcp-system

A **LangGraph multi-agent system** powered by Claude (Anthropic). Four specialized agents collaborate to research, analyze, and produce structured reports on any topic — with safety guardrails, state traceability, and tool use.

## Architecture

```
User Task
    │
    ▼
┌─────────────────────────────────────────────────────┐
│              LangGraph StateGraph                   │
│                                                     │
│  ┌─────────────┐     ┌─────────────┐               │
│  │Orchestrator │────►│ Researcher  │               │
│  │             │     │             │               │
│  │Decomposes   │     │ web_search  │               │
│  │task into    │     │ tool calls  │               │
│  │3-5 subtasks │     └──────┬──────┘               │
│  └─────────────┘            │                      │
│                      ┌──────▼──────┐               │
│                      │   Analyst   │               │
│                      │             │               │
│                      │Synthesizes  │               │
│                      │findings +   │               │
│                      │execute_python│              │
│                      └──────┬───────┘              │
│                             │                      │
│                      ┌──────▼──────┐               │
│                      │   Writer    │               │
│                      │             │               │
│                      │Produces     │               │
│                      │Markdown     │               │
│                      │report       │               │
│                      └──────┬───────┘              │
│                             │                      │
│                     safety_check()                 │
│                     (loop guard)                   │
└─────────────────────────────┼───────────────────────┘
                              │
                            END
                              │
                         Final Report
```

### Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| State management | LangGraph TypedDict | Immutable, append-only, full run traceability |
| Agent communication | Shared state (not message passing) | Avoids message bloat; all agents see full context |
| LLM | Claude claude-sonnet-4-20250514 | Best tool use + instruction following |
| Safety | max_iterations + safety_check() | Prevents infinite loops |
| Tool calling | bind_tools() per agent | Each agent only sees tools it needs |
| Research | DuckDuckGo (no API key) | Zero-friction web search |

## Quickstart

```bash
git clone https://github.com/UdayKumarVeera/multi-agent-mcp-system
cd multi-agent-mcp-system
pip install -r requirements.txt

export ANTHROPIC_API_KEY=your-key-here

# Run pipeline
python main.py "Research Apache Kafka vs Apache Flink and write a technical comparison"

# Save report to file
python main.py "Analyze trends in AI infrastructure" --output report.md
```

## Testing

```bash
pytest tests/ -v
```

## Project Structure

```
multi-agent-mcp-system/
├── main.py                   # CLI entry point
├── agents/
│   └── agents.py             # Orchestrator, Researcher, Analyst, Writer nodes
├── graph/
│   ├── state.py              # AgentState TypedDict + initial_state factory
│   └── workflow.py           # LangGraph StateGraph assembly + run_pipeline()
├── tools/
│   └── tools.py              # web_search, execute_python, summarize_text, format_report
├── tests/
│   └── test_agents.py
└── requirements.txt
```
