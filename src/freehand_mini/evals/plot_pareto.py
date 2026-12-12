"""Generates a Pass Rate vs. Cost Pareto plot from `results.json`.

Uses matplotlib when installed, and always prints a Markdown comparison table
ready to paste into a Medium blog post or GitHub README.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        grouped.setdefault((r["model"], r["harness"]), []).append(r)

    rows: list[dict] = []
    for (model, harness), items in grouped.items():
        n = len(items)
        pass_rate = 100.0 * sum(1 for i in items if i["passed"]) / n
        avg_cost = sum(i["cost_usd"] for i in items) / n
        avg_turns = sum(i["turns"] for i in items) / n
        rows.append(
            {
                "model": model,
                "harness": harness,
                "pass_rate": pass_rate,
                "avg_cost_usd": avg_cost,
                "avg_turns": avg_turns,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Pass Rate vs. Cost Pareto curve.")
    parser.add_argument("results_json", type=Path, default=Path("results.json"), nargs="?")
    parser.add_argument("--out", type=Path, default=Path("pareto.png"))
    args = parser.parse_args()

    records = json.loads(args.results_json.read_text(encoding="utf-8"))
    rows = summarize(records)

    print("| Model | Harness | Pass Rate | Avg Turns | Avg Cost / Task |")
    print("| :--- | :--- | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['model']} | `{r['harness']}` | {r['pass_rate']:.1f}% | "
            f"{r['avg_turns']:.1f} | ${r['avg_cost_usd']:.5f} |"
        )

    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        print("\n[info] Install matplotlib (`pip install 'freehand-mini[plot]'`) to export pareto.png.")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"freehand_mini": "#10b981", "bloated_baseline": "#ef4444"}
    markers = {"freehand_mini": "o", "bloated_baseline": "s"}

    for r in rows:
        h = r["harness"]
        ax.scatter(
            r["avg_cost_usd"],
            r["pass_rate"],
            s=110,
            color=colors.get(h, "#6366f1"),
            marker=markers.get(h, "o"),
            label=f"{r['model']} ({h})",
        )
        ax.annotate(
            f"{r['model']}\n({h})",
            (r["avg_cost_usd"], r["pass_rate"]),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
        )

    ax.set_xlabel("Average Estimated Cost per Task (USD)")
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("Bitter Lesson A/B: Minimal Freehand vs. Bloated Harness")
    ax.set_ylim(0, 108)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print(f"\nSaved Pareto chart to {args.out}")


if __name__ == "__main__":
    main()
