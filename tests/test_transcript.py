import json
from pathlib import Path
import tempfile
import unittest

from freehand_mini.transcript import TranscriptStore


class TestTranscriptStore(unittest.TestCase):
    def test_reload_valid_agent_edit_and_recover_from_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transcript.json"
            store = TranscriptStore(path)
            store.initialize("sys", "solve task")

            # Simulate the model pruning/editing its own transcript cleanly.
            edited = [{"role": "system", "content": "sys"}, {"role": "user", "content": "pruned"}]
            path.write_text(json.dumps(edited), encoding="utf-8")
            reloaded, warn = store.reload()
            self.assertIsNone(warn)
            self.assertEqual(reloaded[1]["content"], "pruned")

            # Simulate the model accidentally writing malformed JSON.
            path.write_text("{bad json", encoding="utf-8")
            recovered, warn = store.reload()
            self.assertIsNotNone(warn)
            self.assertEqual(recovered[1]["content"], "pruned")


if __name__ == "__main__":
    unittest.main()
