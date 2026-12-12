import unittest

from freehand_mini.meter import Meter, TurnUsage


class TestMeter(unittest.TestCase):
    def test_tracks_tokens_cache_and_cost(self) -> None:
        meter = Meter(model="mock")
        line = meter.record_turn(
            TurnUsage(input_tokens=100_000, cached_input_tokens=50_000, output_tokens=10_000)
        )
        # mock pricing: $1/M in, $0.10/M cached, $4/M out
        # 50k uncached * $1/M = 0.05; 50k cached * $0.10/M = 0.005; 10k out * $4/M = 0.04 => 0.095
        self.assertAlmostEqual(meter.total_cost_usd, 0.095, places=6)
        self.assertIn("turn=1", line)
        self.assertIn("50% cached", line)
        self.assertIn("cost=$0.0950", line)


if __name__ == "__main__":
    unittest.main()
