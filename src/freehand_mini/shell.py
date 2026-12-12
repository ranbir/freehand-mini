"""Single `bash` tool with model-chosen dynamic timeouts and optional Docker isolation."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
import time
from pathlib import Path


@dataclass
class ShellResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float

    def format_for_model(self, max_chars: int = 12_000) -> str:
        """Formats shell output cleanly without silently discarding tail errors."""
        parts: list[str] = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        combined = "\n".join(parts).strip() or "(no output)"

        if len(combined) > max_chars:
            head = max_chars // 2
            tail = max_chars - head
            omitted = len(combined) - max_chars
            combined = (
                f"{combined[:head]}\n"
                f"... [truncated {omitted:,} chars; redirect to a file if needed] ...\n"
                f"{combined[-tail:]}"
            )

        status = "TIMEOUT" if self.timed_out else f"exit={self.exit_code}"
        return f"[{status} | {self.duration_seconds:.2f}s]\n{combined}"


class BashTool:
    """Executes shell commands in a workspace with model-selected timeouts."""

    TOOL_SCHEMA = {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash command in the workspace. You choose the timeout "
                "(1 to 1800 seconds). Prefer writing scripts or redirecting "
                "large outputs to files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 120, max 1800).",
                        "default": 120,
                    },
                },
                "required": ["command"],
            },
        },
    }

    def __init__(
        self,
        workspace: Path,
        *,
        default_timeout: int = 120,
        max_timeout: int = 1800,
        docker_image: str | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.default_timeout = default_timeout
        self.max_timeout = max_timeout
        self.docker_image = docker_image

    def run(self, command: str, timeout_seconds: int | None = None) -> ShellResult:
        timeout = self.default_timeout if timeout_seconds is None else int(timeout_seconds)
        timeout = max(1, min(timeout, self.max_timeout))

        if self.docker_image:
            argv = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{self.workspace}:/workspace",
                "-w",
                "/workspace",
                self.docker_image,
                "bash",
                "-lc",
                command,
            ]
            cwd = None
        else:
            argv = ["bash", "-lc", command]
            cwd = self.workspace

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return ShellResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                duration_seconds=time.monotonic() - t0,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ShellResult(
                exit_code=-1,
                stdout=stdout,
                stderr=f"{stderr}\nCommand timed out after {timeout}s.".strip(),
                timed_out=True,
                duration_seconds=time.monotonic() - t0,
            )
