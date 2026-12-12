"""Reproducible A/B evaluation runner: Freehand Minimal vs. Bloated Baseline.

Supports both:
- Live API models via LiteLLM (`freehand-mini ab --models gemini/gemini-2.5-pro gpt-4o-mini`)
- Deterministic offline `--dry-run` mode demonstrating the paper's "Crutch vs. Cage"
  model-tier flip without spending API credits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from typing import Any

from ..agent import FreehandAgent
from ..bloated_agent import BloatedAgent
from ..llm import LLMClient, LLMResponse, LiteLLMClient, ScriptedMockLLM, ToolCall
from ..meter import TurnUsage
from .tasks import BENCHMARK_TASKS, EvalTask


@dataclass
class TaskEvalRecord:
    task_id: str
    model: str
    harness: str
    passed: bool
    turns: int
    tool_calls: int
    cost_usd: float
    elapsed_seconds: float
    total_input_tokens: int
    total_output_tokens: int


def _make_dry_run_solver(task: EvalTask, model_tier: str, harness: str) -> LLMClient:
    """Offline mock that actually executes real shell/file operations in the workspace.

    Models two realistic behaviors observed in arXiv:2612.02442:
    - `mock-frontier`: solves cleanly in 1-2 composable bash turns under Freehand;
      under Bloated, forced `submit_plan` + `list_dir` + `read_file` + `write_file`
      adds extra turns and token cost.
    - `mock-small`: benefits from structured tools in Bloated, but misses an edge
      case on 1 task when left unguided in Freehand.
    """
    solutions_bash: dict[str, str] = {
        "bugfix_moving_avg": (
            "python3 -c \"p='calc.py'; s=open(p).read().replace('len(values) - window', "
            "'len(values) - window + 1'); open(p,'w').write(s)\""
        ),
        "log_error_counts": (
            "python3 -c \"import json,re,collections; c=collections.Counter(); "
            "[c.update([re.search(r'service=(\\w+)', l).group(1)]) for l in open('server.log') if ' ERROR ' in l]; "
            "open('error_counts.json','w').write(json.dumps(dict(c)))\""
        ),
        "csv_dedup_totals": (
            "python3 -c \"import csv,json,collections; seen=set(); t=collections.Counter(); "
            "rows=[r for r in csv.DictReader(open('sales.csv'))]; "
            "[t.update({r['region']:int(r['amount'])}) for r in rows "
            "if tuple(r.items()) not in seen and not seen.add(tuple(r.items())) and int(r['amount'])>=0]; "
            "open('totals.json','w').write(json.dumps(dict(t)))\""
        ),
        "multifile_rename": (
            "python3 -c \"import pathlib; "
            "[p.write_text(p.read_text().replace('old_name','compute_double')) "
            "for p in pathlib.Path('pkg').glob('*.py')]\""
        ),
        "deep_merge_json": (
            "python3 -c \"import json; b=json.load(open('configs/base.json')); "
            "p=json.load(open('configs/prod.json')); b['timeout']=p['timeout']; "
            "b['features'].update(p['features']); json.dump(b, open('merged.json','w'))\""
        ),
    }

    def handler(messages: list[dict[str, Any]], tools: list[dict[str, Any]], step: int) -> LLMResponse:
        del messages, tools
        if harness == "freehand":
            # Simulate smaller model struggling without guardrails on 1 of 5 tasks.
            if model_tier == "mock-small" and task.id == "csv_dedup_totals":
                return LLMResponse(
                    content="Done (missed duplicate check).",
                    usage=TurnUsage(input_tokens=1100, cached_input_tokens=400, output_tokens=120),
                )
            if step == 1:
                return LLMResponse(
                    content="Running a single composable command.",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="bash",
                            arguments={"command": solutions_bash[task.id], "timeout_seconds": 60},
                        )
                    ],
                    usage=TurnUsage(input_tokens=1200, cached_input_tokens=600, output_tokens=140),
                )
            return LLMResponse(
                content="Solved and verified.",
                usage=TurnUsage(input_tokens=1600, cached_input_tokens=1200, output_tokens=60),
            )

        # Bloated harness: forced plan -> list_dir -> run_command -> final summary
        if step == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(id="b1", name="submit_plan", arguments={"plan": f"Solve {task.id}"})],
                usage=TurnUsage(input_tokens=2600, cached_input_tokens=0, output_tokens=180),
            )
        if step == 2:
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(id="b2", name="list_dir", arguments={"path": "."})],
                usage=TurnUsage(input_tokens=3100, cached_input_tokens=1200, output_tokens=90),
            )
        if step == 3:
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(id="b3", name="run_command", arguments={"command": solutions_bash[task.id]})],
                usage=TurnUsage(input_tokens=3800, cached_input_tokens=1500, output_tokens=160),
            )
        return LLMResponse(
            content="## Plan\nCompleted.\n## Verification\nPassed.",
            usage=TurnUsage(input_tokens=4400, cached_input_tokens=1600, output_tokens=210),
        )

    return ScriptedMockLLM(model=model_tier, handler=handler)


def run_benchmark(
    *,
    models: list[str],
    dry_run: bool = False,
    output_path: Path | None = Path("results.json"),
    max_turns: int = 20,
) -> list[TaskEvalRecord]:
    records: list[TaskEvalRecord] = []
    model_list = ["mock-frontier", "mock-small"] if dry_run else models

    for model_name in model_list:
        for harness_name in ("freehand", "bloated"):
            for task in BENCHMARK_TASKS:
                with tempfile.TemporaryDirectory(prefix=f"fh_{task.id}_") as tmp:
                    ws = Path(tmp)
                    task.setup(ws)
                    client: LLMClient = (
                        _make_dry_run_solver(task, model_name, harness_name)
                        if dry_run
                        else LiteLLMClient(model=model_name)
                    )
                    if harness_name == "freehand":
                        res = FreehandAgent(client, ws, max_turns=max_turns).run(task.prompt)
                    else:
                        res = BloatedAgent(client, ws, max_turns=max_turns).run(task.prompt)

                    passed = False
                    try:
                        passed = bool(task.verify(ws))
                    except Exception:  # noqa: BLE001
                        passed = False

                    records.append(
                        TaskEvalRecord(
                            task_id=task.id,
                            model=model_name,
                            harness=res.harness,
                            passed=passed,
                            turns=res.turns,
                            tool_calls=res.tool_calls,
                            cost_usd=res.total_cost_usd,
                            elapsed_seconds=res.elapsed_seconds,
                            total_input_tokens=res.total_input_tokens,
                            total_output_tokens=res.total_output_tokens,
                        )
                    )

    if output_path is not None:
        output_path.write_text(
            json.dumps([asdict(r) for r in records], indent=2),
            encoding="utf-8",
        )

    _print_summary(records)
    return records


def _print_summary(records: list[TaskEvalRecord]) -> None:
    grouped: dict[tuple[str, str], list[TaskEvalRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.model, rec.harness), []).append(rec)

    print("\n=== A/B Benchmark Summary ===")
    print(f"{'Model':<24} {'Harness':<18} {'Pass Rate':<12} {'Avg Turns':<10} {'Total Cost':<12}")
    print("-" * 80)
    for (model, harness), items in grouped.items():
        passes = sum(1 for i in items if i.passed)
        rate = f"{passes}/{len(items)} ({100.0 * passes / len(items):.0f}%)"
        avg_turns = sum(i.turns for i in items) / len(items)
        total_cost = sum(i.cost_usd for i in items)
        print(f"{model:<24} {harness:<18} {rate:<12} {avg_turns:<10.1f} ${total_cost:<11.5f}")
