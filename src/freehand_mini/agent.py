"""The minimal Freehand-style agent loop (~120 LOC).

Three ingredients, zero hidden heuristics:
1. A ~200-word runtime description (`prompt.md`)
2. A single `bash` tool with model-chosen timeouts
3. Model-editable `transcript.json` memory + a per-turn resource meter
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLMClient
from .meter import Meter
from .shell import BashTool
from .transcript import TranscriptStore


PROMPT_PATH = Path(__file__).parent / "prompt.md"


@dataclass
class RunResult:
    harness: str
    model: str
    final_answer: str
    turns: int
    tool_calls: int
    total_cost_usd: float
    elapsed_seconds: float
    total_input_tokens: int
    total_output_tokens: int
    transcript_path: str
    extra: dict[str, object] = field(default_factory=dict)


class FreehandAgent:
    """Minimal agent harness inspired by Freehand (arXiv:2612.02442)."""

    def __init__(
        self,
        llm: LLMClient,
        workspace: Path,
        *,
        max_turns: int = 30,
        docker_image: str | None = None,
        transcript_name: str = ".freehand_transcript.json",
    ) -> None:
        self.llm = llm
        self.workspace = workspace.resolve()
        self.max_turns = max_turns
        self.shell = BashTool(self.workspace, docker_image=docker_image)
        self.transcript = TranscriptStore(self.workspace / transcript_name)

    def _build_system_prompt(self) -> str:
        template = PROMPT_PATH.read_text(encoding="utf-8")
        return template.format(transcript_path=self.transcript.path.name)

    def run(self, task: str) -> RunResult:
        meter = Meter(model=self.llm.model)
        messages = self.transcript.initialize(self._build_system_prompt(), task)
        tool_call_count = 0
        final_answer = ""

        for _ in range(self.max_turns):
            # Reload transcript from disk in case the model pruned/edited its own memory.
            messages, warning = self.transcript.reload()
            if warning:
                messages.append({"role": "user", "content": warning})

            response = self.llm.complete(messages, tools=[BashTool.TOOL_SCHEMA])
            meter_line = meter.record_turn(response.usage)
            messages.append(response.to_assistant_message())

            if not response.tool_calls:
                final_answer = response.content
                self.transcript.save(messages)
                break

            for call in response.tool_calls:
                tool_call_count += 1
                if call.name != "bash":
                    output = f"[error] Unknown tool '{call.name}'. Only 'bash' is available."
                else:
                    cmd = str(call.arguments.get("command", ""))
                    timeout = call.arguments.get("timeout_seconds")
                    result = self.shell.run(cmd, timeout_seconds=timeout)
                    output = result.format_for_model()

                # Append the live meter right after tool output so the model sees
                # exact context size, cache hit rate, dollar cost, and wall time.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": f"{output}\n\n{meter_line}",
                    }
                )

            # Persist before the next reload; if the command itself edited
            # transcript.json, we preserve the agent's edits for earlier turns
            # while keeping the latest tool exchange appended.
            disk_msgs, disk_warn = self.transcript.reload()
            if disk_warn is None and len(disk_msgs) < len(messages) - (len(response.tool_calls) + 1):
                # Agent intentionally pruned history during the bash call!
                pruned = disk_msgs + messages[-(len(response.tool_calls) + 1) :]
                self.transcript.save(pruned)
            else:
                self.transcript.save(messages)
        else:
            final_answer = "[stopped] Reached max_turns without a final response."

        stats = meter.summary()
        return RunResult(
            harness="freehand_mini",
            model=self.llm.model,
            final_answer=final_answer,
            turns=int(stats["turns"]),
            tool_calls=tool_call_count,
            total_cost_usd=float(stats["total_cost_usd"]),
            elapsed_seconds=float(stats["elapsed_seconds"]),
            total_input_tokens=int(stats["total_input_tokens"]),
            total_output_tokens=int(stats["total_output_tokens"]),
            transcript_path=str(self.transcript.path),
        )
