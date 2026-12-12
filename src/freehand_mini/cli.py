"""CLI entrypoint for `freehand-mini`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .agent import FreehandAgent
from .bloated_agent import BloatedAgent
from .evals.run_ab import run_benchmark
from .llm import LiteLLMClient


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="freehand-mini",
        description="Minimal Bitter Lesson agent harness + A/B harness benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a single task in a workspace.")
    run_p.add_argument("task", help="Task prompt to solve.")
    run_p.add_argument("--model", default="gemini/gemini-2.5-pro", help="LiteLLM model string.")
    run_p.add_argument("--workspace", type=Path, default=Path.cwd(), help="Working directory.")
    run_p.add_argument("--harness", choices=["freehand", "bloated"], default="freehand")
    run_p.add_argument("--max-turns", type=int, default=30)
    run_p.add_argument("--docker-image", default=None, help="Optional Docker image for sandboxing.")

    ab_p = sub.add_parser("ab", help="Run the A/B benchmark (Freehand vs Bloated).")
    ab_p.add_argument(
        "--models",
        nargs="+",
        default=["mock-frontier", "mock-small"],
        help="List of LiteLLM model names (ignored with --dry-run).",
    )
    ab_p.add_argument("--dry-run", action="store_true", help="Use deterministic offline mock models.")
    ab_p.add_argument("--output", type=Path, default=Path("results.json"))
    ab_p.add_argument("--max-turns", type=int, default=20)

    args = parser.parse_args(argv)

    if args.command == "run":
        client = LiteLLMClient(model=args.model)
        if args.harness == "freehand":
            agent = FreehandAgent(
                client,
                args.workspace,
                max_turns=args.max_turns,
                docker_image=args.docker_image,
            )
        else:
            agent = BloatedAgent(
                client,
                args.workspace,
                max_turns=args.max_turns,
                docker_image=args.docker_image,
            )
        result = agent.run(args.task)
        print(result.final_answer)
        print(
            f"\n--- {result.harness} ({result.model}) | "
            f"turns={result.turns} | tools={result.tool_calls} | "
            f"cost=${result.total_cost_usd:.4f} | time={result.elapsed_seconds:.2f}s ---"
        )
        return 0

    if args.command == "ab":
        run_benchmark(
            models=args.models,
            dry_run=args.dry_run,
            output_path=args.output,
            max_turns=args.max_turns,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
