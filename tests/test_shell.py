from pathlib import Path
import tempfile
import unittest

from freehand_mini.shell import BashTool


class TestBashTool(unittest.TestCase):
    def test_runs_command_and_enforces_dynamic_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tool = BashTool(Path(tmp))
            res = tool.run("echo hello_freehand", timeout_seconds=10)
            self.assertEqual(res.exit_code, 0)
            self.assertFalse(res.timed_out)
            self.assertIn("hello_freehand", res.stdout)

            timeout_res = tool.run("sleep 3", timeout_seconds=1)
            self.assertTrue(timeout_res.timed_out)
            self.assertIn("TIMEOUT", timeout_res.format_for_model())


if __name__ == "__main__":
    unittest.main()
