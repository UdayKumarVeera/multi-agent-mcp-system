"""
Multi-Agent MCP System — entry point.

Usage:
  python main.py "Research the latest advances in RAG pipelines and write a technical summary"
  python main.py --task "Analyze Apache Kafka vs Apache Flink for real-time pipelines"
"""
import argparse
import asyncio
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

from graph.workflow import run_pipeline


async def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Research & Analysis Pipeline")
    parser.add_argument(
        "task",
        nargs="?",
        default="Research the latest trends in data engineering and write a concise technical report.",
        help="Task description for the agent pipeline",
    )
    parser.add_argument("--task", dest="task_flag", default=None, help="Task (alternative to positional)")
    parser.add_argument("--max-iterations", type=int, default=10, help="Max agent iterations")
    parser.add_argument("--output", default=None, help="Save report to file path")

    args = parser.parse_args()
    task = args.task_flag or args.task

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: Set ANTHROPIC_API_KEY environment variable.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Task: {task}")
    print(f"{'='*60}\n")

    result = await run_pipeline(task=task, max_iterations=args.max_iterations)

    print(f"\n{'='*60}")
    print(f"STATUS: {result['status'].upper()}")
    print(f"Iterations: {result['iterations']}")
    print(f"Subtasks completed: {len(result['completed_tasks'])}")
    print(f"Research queries: {result['research_count']}")
    print(f"{'='*60}\n")
    print("FINAL REPORT:")
    print("-" * 60)
    print(result["final_report"])

    if args.output:
        with open(args.output, "w") as f:
            f.write(result["final_report"])
        print(f"\nReport saved to {args.output}")

    return result


if __name__ == "__main__":
    asyncio.run(main())
