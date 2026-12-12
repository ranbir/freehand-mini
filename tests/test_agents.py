import json
from pathlib import Path
import tempfile
import unittest

from freehand_mini.agent import FreehandAgent
from freehand_mini.evals.run_ab import run_benchmark
from freehand_mini.llm import LLMResponse, ScriptedMockLLM, ToolCall
from freehand_mini.meter import TurnUsage


class TestAgentsAndEvals(unittest.TestCase):
    def test_freehand_agent_self_pruning_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)

            def handler(messages, tools, step):
                if step == 1:
                    # Agent edits its own transcript to verify self-managed memory works.
                    cmd = (
                        "python3 -c \"import json; p='.freehand_transcript.json'; "
                        "m=json.load(open(p)); m.append({'role':'user','content':'note'}); "
                        "json.dump(m, open(p,'w')); print('ok')\""
                    )
                    return LLMResponse(
                        content="checking",
                        tool_calls=[ToolCall(id="t1", name="bash", arguments={"command": cmd})],
                        usage=TurnUsage(input_tokens=500, cached_input_tokens=0, output_tokens=50),
                    )
                # Confirm meter line was attached to tool output.
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                self.assertTrue(tool_msgs)
                self.assertIn("[meter] turn=1", tool_msgs[-1]["content"])
                return LLMResponse(
                    content="All done.",
                    usage=TurnUsage(input_tokens=700, cached_input_tokens=400, output_tokens=20),
                )

            agent = FreehandAgent(ScriptedMockLLM("mock", handler), ws)
            res = agent.run("Say hello")
            self.assertEqual(res.final_answer, "All done.")
            self.assertEqual(res.turns, 2)
            self.assertEqual(res.tool_calls, 1)
            self.assertTrue(Path(res.transcript_path).exists())

    def test_ab_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.json"
            records = run_benchmark(models=[], dry_run=True, output_path=out)
            # 2 models x 2 harnesses x 5 tasks = 20 records
            self.assertEqual(len(records), 20)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded), 20)

            frontier_fh = [r for r in records if r.model == "mock-frontier" and r.harness == "freehand_mini"]
            frontier_bl = [r for r in records if r.model == "mock-frontier" and r.harness == "bloated_baseline"]
            self.assertTrue(all(r.passed for r in frontier_fh))
            self.assertTrue(all(r.passed for r in frontier_bl))
            # Freehand should use fewer turns and lower cost on mock-frontier.
            self.assertLess(
                sum(r.cost_usd for r in frontier_fh),
                sum(r.cost_usd for r in frontier_bl),
            )


if __name__ == "__main__":
    unittest.main()
