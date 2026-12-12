"""Five self-contained, verifiable CLI/coding benchmark tasks.

Each task creates an isolated temporary workspace with realistic files and
provides a deterministic `verify(workspace) -> bool` function.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class EvalTask:
    id: str
    title: str
    prompt: str
    setup: Callable[[Path], None]
    verify: Callable[[Path], bool]


def _setup_bugfix(ws: Path) -> None:
    (ws / "calc.py").write_text(
        "def moving_average(values, window):\n"
        "    if window <= 0:\n"
        "        raise ValueError('window must be positive')\n"
        "    # BUG: off-by-one slice drops the final window\n"
        "    return [sum(values[i:i+window]) / window for i in range(len(values) - window)]\n",
        encoding="utf-8",
    )
    (ws / "test_calc.py").write_text(
        "from calc import moving_average\n\n"
        "def test_basic():\n"
        "    assert moving_average([2, 4, 6, 8], 2) == [3.0, 5.0, 7.0]\n"
        "    assert moving_average([10, 20], 2) == [15.0]\n",
        encoding="utf-8",
    )


def _verify_bugfix(ws: Path) -> bool:
    ns: dict[str, object] = {}
    code = (ws / "calc.py").read_text(encoding="utf-8")
    exec(code, ns)  # noqa: S102
    fn = ns["moving_average"]
    return fn([2, 4, 6, 8], 2) == [3.0, 5.0, 7.0] and fn([10, 20], 2) == [15.0]  # type: ignore[operator]


def _setup_log_agg(ws: Path) -> None:
    lines = [
        "2026-12-01T10:00:01Z INFO service=auth latency_ms=12 status=200",
        "2026-12-01T10:00:02Z ERROR service=billing latency_ms=420 status=500",
        "2026-12-01T10:00:03Z ERROR service=billing latency_ms=310 status=503",
        "2026-12-01T10:00:04Z WARN service=search latency_ms=95 status=429",
        "2026-12-01T10:00:05Z ERROR service=auth latency_ms=250 status=500",
        "2026-12-01T10:00:06Z INFO service=billing latency_ms=40 status=200",
    ]
    (ws / "server.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verify_log_agg(ws: Path) -> bool:
    out = ws / "error_counts.json"
    if not out.exists():
        return False
    data = json.loads(out.read_text(encoding="utf-8"))
    return data == {"billing": 2, "auth": 1}


def _setup_csv_clean(ws: Path) -> None:
    (ws / "sales.csv").write_text(
        "id,region,amount\n"
        "1,us,100\n"
        "2,eu,200\n"
        "2,eu,200\n"
        "3,us,-50\n"
        "4,apac,150\n"
        "5,eu,50\n",
        encoding="utf-8",
    )


def _verify_csv_clean(ws: Path) -> bool:
    out = ws / "totals.json"
    if not out.exists():
        return False
    data = json.loads(out.read_text(encoding="utf-8"))
    return data == {"us": 100, "eu": 250, "apac": 150}


def _setup_refactor(ws: Path) -> None:
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    (ws / "pkg" / "a.py").write_text("from pkg.b import old_name\nVAL = old_name(3)\n", encoding="utf-8")
    (ws / "pkg" / "b.py").write_text("def old_name(x):\n    return x * 2\n", encoding="utf-8")
    (ws / "pkg" / "c.py").write_text("from pkg.b import old_name\nRES = old_name(7)\n", encoding="utf-8")


def _verify_refactor(ws: Path) -> bool:
    texts = [(ws / "pkg" / f).read_text(encoding="utf-8") for f in ("a.py", "b.py", "c.py")]
    return all("old_name" not in t and "compute_double" in t for t in texts)


def _setup_json_merge(ws: Path) -> None:
    (ws / "configs").mkdir(parents=True, exist_ok=True)
    (ws / "configs" / "base.json").write_text(
        json.dumps({"timeout": 30, "retries": 2, "features": {"cache": True, "trace": False}}),
        encoding="utf-8",
    )
    (ws / "configs" / "prod.json").write_text(
        json.dumps({"timeout": 120, "features": {"trace": True}}),
        encoding="utf-8",
    )


def _verify_json_merge(ws: Path) -> bool:
    out = ws / "merged.json"
    if not out.exists():
        return False
    data = json.loads(out.read_text(encoding="utf-8"))
    return data == {"timeout": 120, "retries": 2, "features": {"cache": True, "trace": True}}


BENCHMARK_TASKS: list[EvalTask] = [
    EvalTask(
        id="bugfix_moving_avg",
        title="Fix off-by-one moving average bug",
        prompt="Fix the bug in `calc.py` so that `test_calc.py` passes.",
        setup=_setup_bugfix,
        verify=_verify_bugfix,
    ),
    EvalTask(
        id="log_error_counts",
        title="Aggregate ERROR counts by service",
        prompt=(
            "Parse `server.log` and write `error_counts.json` mapping each service name "
            "that has at least one `ERROR` line to its integer count of `ERROR` lines."
        ),
        setup=_setup_log_agg,
        verify=_verify_log_agg,
    ),
    EvalTask(
        id="csv_dedup_totals",
        title="Deduplicate CSV and sum positive amounts",
        prompt=(
            "Read `sales.csv`, drop exact duplicate rows and rows with negative `amount`, "
            "and write `totals.json` mapping each `region` to its integer total `amount`."
        ),
        setup=_setup_csv_clean,
        verify=_verify_csv_clean,
    ),
    EvalTask(
        id="multifile_rename",
        title="Rename symbol across package",
        prompt="Rename `old_name` to `compute_double` across all files in `pkg/`.",
        setup=_setup_refactor,
        verify=_verify_refactor,
    ),
    EvalTask(
        id="deep_merge_json",
        title="Deep-merge base and prod JSON configs",
        prompt=(
            "Deep-merge `configs/base.json` with overrides from `configs/prod.json` "
            "and write the result to `merged.json`."
        ),
        setup=_setup_json_merge,
        verify=_verify_json_merge,
    ),
]
