"""A deliberately over-engineered ("crutch / cage") baseline harness for A/B evals.

Contrasts with `FreehandAgent` along the exact four axes highlighted in
arXiv:2612.02442:
1. Verbose prescriptive system prompt with rigid workflow rules.
2. Six narrow, specialized tools instead of one composable `bash` tool.
3. Hardcoded short command timeout (30s) with no model control.
4. Automatic sliding-window context compaction and no resource meter.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .agent import RunResult
from .llm import LLMClient
from .meter import Meter
from .shell import BashTool


BLOATED_SYSTEM_PROMPT = """You are a strictly governed Software Engineering Assistant.
You MUST obey EVERY rule below without exception:

## Mandatory Workflow
1. ALWAYS call `submit_plan` before inspecting any files or running any commands.
2. ALWAYS call `list_dir` before calling `read_file`.
3. NEVER read a file without first verifying its path via `list_dir` or `grep_search`.
4. NEVER modify a file until you have read the entire file via `read_file`.
5. ALWAYS prefer `grep_search`, `list_dir`, `read_file`, and `write_file` over `run_command`.
6. Only use `run_command` for running tests. Commands are capped at 30 seconds.
7. After every file edit, re-read the file via `read_file` to verify contents.
8. Before finishing, re-run tests via `run_command` and produce a structured summary
   containing sections: ## Plan, ## Files Changed, ## Verification, and ## Risks.
9. Keep intermediate reasoning structured and avoid ad-hoc shell pipelines.
10. If a command times out at 30 seconds, break the work into smaller chunks and retry.
"""


BLOATED_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "submit_plan",
            "description": "Record your step-by-step execution plan before starting work.",
            "parameters": {
                "type": "object",
                "properties": {"plan": {"type": "string"}},
                "required": ["plan"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside a relative path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file at a relative path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a text file at a relative path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex pattern across files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command (hardcoded 30s timeout).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


class BloatedAgent:
    """Traditional rigid multi-tool harness with automatic context compaction."""

    def __init__(
        self,
        llm: LLMClient,
        workspace: Path,
        *,
        max_turns: int = 30,
        hardcoded_timeout: int = 30,
        auto_compact_after_messages: int = 14,
        docker_image: str | None = None,
    ) -> None:
        self.llm = llm
        self.workspace = workspace.resolve()
        self.max_turns = max_turns
        self.hardcoded_timeout = hardcoded_timeout
        self.auto_compact_after_messages = auto_compact_after_messages
        self.shell = BashTool(
            self.workspace,
            default_timeout=hardcoded_timeout,
            max_timeout=hardcoded_timeout,
            docker_image=docker_image,
        )

    def _safe_path(self, rel_path: str) -> Path:
        target = (self.workspace / rel_path).resolve()
        if self.workspace not in target.parents and target != self.workspace:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "submit_plan":
            return f"[plan recorded] {args.get('plan', '')[:200]}"
        if name == "list_dir":
            target = self._safe_path(str(args.get("path", ".")))
            if not target.exists():
                return f"[error] Directory not found: {target}"
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return "\n".join(entries) or "(empty directory)"
        if name == "read_file":
            target = self._safe_path(str(args["path"]))
            if not target.is_file():
                return f"[error] File not found: {args['path']}"
            return target.read_text(encoding="utf-8", errors="replace")[:12_000]
        if name == "write_file":
            target = self._safe_path(str(args["path"]))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(args["content"]), encoding="utf-8")
            return f"[ok] Wrote {len(str(args['content']))} bytes to {args['path']}"
        if name == "grep_search":
            pattern = re.compile(str(args["pattern"]))
            hits: list[str] = []
            for p in sorted(self.workspace.rglob("*")):
                if p.is_file() and p.stat().st_size < 200_000:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                    for idx, line in enumerate(text.splitlines(), 1):
                        if pattern.search(line):
                            hits.append(f"{p.relative_to(self.workspace)}:{idx}: {line}")
            return "\n".join(hits[:100]) or "(no matches)"
        if name == "run_command":
            res = self.shell.run(str(args["command"]), timeout_seconds=self.hardcoded_timeout)
            return res.format_for_model()
        return f"[error] Unknown tool: {name}"

    def _maybe_compact(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        """Rigid automatic sliding-window compaction (often busts prompt caches!)."""
        if len(messages) <= self.auto_compact_after_messages:
            return messages, False
        head = messages[:2]
        tail = messages[-8:]
        dropped = len(messages) - len(head) - len(tail)
        summary = {
            "role": "user",
            "content": f"[auto-compaction] Dropped {dropped} earlier messages to save context.",
        }
        return head + [summary] + tail, True

    def run(self, task: str) -> RunResult:
        meter = Meter(model=self.llm.model)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": BLOATED_SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        tool_call_count = 0
        compactions = 0
        final_answer = ""

        for _ in range(self.max_turns):
            messages, did_compact = self._maybe_compact(messages)
            if did_compact:
                compactions += 1

            response = self.llm.complete(messages, tools=BLOATED_TOOLS)
            meter.record_turn(response.usage)  # Measured externally, NOT shown to the model.
            messages.append(response.to_assistant_message())

            if not response.tool_calls:
                final_answer = response.content
                break

            for call in response.tool_calls:
                tool_call_count += 1
                try:
                    output = self._dispatch_tool(call.name, call.arguments)
                except Exception as exc:  # noqa: BLE001
                    output = f"[error] {exc}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": output,
                    }
                )
        else:
            final_answer = "[stopped] Reached max_turns without a final response."

        transcript_file = self.workspace / ".bloated_transcript.json"
        transcript_file.write_text(json.dumps(messages, indent=2), encoding="utf-8")
        stats = meter.summary()
        return RunResult(
            harness="bloated_baseline",
            model=self.llm.model,
            final_answer=final_answer,
            turns=int(stats["turns"]),
            tool_calls=tool_call_count,
            total_cost_usd=float(stats["total_cost_usd"]),
            elapsed_seconds=float(stats["elapsed_seconds"]),
            total_input_tokens=int(stats["total_input_tokens"]),
            total_output_tokens=int(stats["total_output_tokens"]),
            transcript_path=str(transcript_file),
            extra={"auto_compactions": compactions},
        )
