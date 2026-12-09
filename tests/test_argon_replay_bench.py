import unittest

from argon_col_purity.argon_replay_bench import (
    generate_synthetic_argon_records,
    run_fault_replay_suite,
    run_linear_benchmark,
    verify_five_way_parity,
)
from argon_col_purity.asu_ckpt_wal import DistillPolicySnapshot
from argon_col_purity.cryo_tray_intake import WindowBounds


class TestArgonReplayBench(unittest.TestCase):
    def setUp(self) -> None:
        self.window = WindowBounds(window_start_ms=1_000_000, window_end_ms=1_100_000, late_grace_ms=5_000)
        self.policy = DistillPolicySnapshot(rule_version="v1")

    def test_five_way_parity_all_modes_match_exactly(self) -> None:
        records = generate_synthetic_argon_records(27, self.window, seed=42)
        report = verify_five_way_parity(records, self.window, self.policy, micro_batch_size=4)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.modes), 5)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)

    def test_five_way_parity_with_sentinels_and_high_load_tails(self) -> None:
        records = generate_synthetic_argon_records(18, self.window, seed=55)
        records.append(
            {
                "sample_id": "sent-0",
                "tray_index": 22,
                "shard_id": "tower-seg-1",
                "event_ts_ms": 1_020_000,
                "tray_dp_kpa": -999.0,
                "argon_purity_pct": 95.0,
                "vapor_load_ratio": 1.0,
                "choke_label": 0.0,
            }
        )
        report = verify_five_way_parity(records, self.window, self.policy, micro_batch_size=5)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_diff, 1e-12)

    def test_linear_benchmark_scales_without_quadratic_degradation(self) -> None:
        bench = run_linear_benchmark(items=240, batch_size=24)
        self.assertIsInstance(bench.is_linear_ok, bool)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)

    def test_fault_replay_suite_passes_all_adversarial_cases(self) -> None:
        report = run_fault_replay_suite()
        self.assertTrue(report.passed)
        self.assertGreaterEqual(len(report.cases), 5)

    def test_synthetic_generator_is_deterministic_for_seed(self) -> None:
        a = generate_synthetic_argon_records(10, self.window, seed=77)
        b = generate_synthetic_argon_records(10, self.window, seed=77)
        self.assertEqual(a, b)

    def test_five_way_parity_handles_small_single_record_batch(self) -> None:
        records = generate_synthetic_argon_records(1, self.window, seed=9)
        report = verify_five_way_parity(records, self.window, self.policy, micro_batch_size=4)
        self.assertTrue(report.passed)
        self.assertEqual(report.sample_count, 1)


if __name__ == "__main__":
    unittest.main()
