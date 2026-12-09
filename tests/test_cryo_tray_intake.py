import unittest

from argon_col_purity.cryo_tray_intake import (
    IntakeValidationError,
    WindowBoundaryError,
    WindowBounds,
    ingest_and_chunk,
    partition_by_shard,
)


class TestCryoTrayIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.window = WindowBounds(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=2_000)

    def test_future_timestamp_leakage_raises_window_boundary_error(self) -> None:
        records = [
            {
                "sample_id": "s-future",
                "tray_index": 12,
                "shard_id": "seg-a",
                "event_ts_ms": 20_001,
                "tray_dp_kpa": 18.5,
                "argon_purity_pct": 95.2,
            }
        ]
        with self.assertRaises(WindowBoundaryError):
            ingest_and_chunk("b-future", records, self.window, "v1")

    def test_expired_late_sample_rejected_while_grace_sample_tagged(self) -> None:
        records = [
            {"sample_id": "too-old", "tray_index": 1, "shard_id": "s0", "event_ts_ms": 7_999, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0},
            {"sample_id": "in-grace", "tray_index": 2, "shard_id": "s0", "event_ts_ms": 8_500, "tray_dp_kpa": 18.1, "argon_purity_pct": 95.1},
            {"sample_id": "on-time", "tray_index": 3, "shard_id": "s0", "event_ts_ms": 12_000, "tray_dp_kpa": 18.2, "argon_purity_pct": 95.2},
        ]
        env = ingest_and_chunk("b-late", records, self.window, "v1", micro_batch_size=4)
        self.assertEqual(env.rejected_late, 1)
        self.assertEqual(env.total_valid, 2)
        samples = env.micro_batches[0].samples
        self.assertTrue(samples[0].is_late)
        self.assertFalse(samples[1].is_late)

    def test_tail_padding_creates_zero_weight_slots(self) -> None:
        records = [
            {"sample_id": f"r{i}", "tray_index": i, "shard_id": "s0", "event_ts_ms": 11_000 + i, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0}
            for i in range(5)
        ]
        env = ingest_and_chunk("b-pad", records, self.window, "v1", micro_batch_size=4, pad_to_batch_size=True)
        self.assertEqual(len(env.micro_batches), 2)
        self.assertEqual(env.micro_batches[1].valid_slot_count, 1)
        self.assertEqual(env.micro_batches[1].padding_slot_count, 3)
        for pad_slot in env.micro_batches[1].samples[1:]:
            self.assertTrue(pad_slot.is_padding)
            self.assertEqual(pad_slot.sample_weight, 0.0)

    def test_payload_digest_is_permutation_and_padding_invariant(self) -> None:
        base = [
            {"sample_id": f"r{i}", "tray_index": i, "shard_id": f"s{i % 2}", "event_ts_ms": 11_000 + i, "tray_dp_kpa": 18.0 + i * 0.1, "argon_purity_pct": 95.0}
            for i in range(4)
        ]
        env_a = ingest_and_chunk("b1", base, self.window, "v1", micro_batch_size=3, pad_to_batch_size=True)
        env_b = ingest_and_chunk("b1", list(reversed(base)), self.window, "v1", micro_batch_size=2, pad_to_batch_size=False)
        self.assertEqual(env_a.payload_digest, env_b.payload_digest)

    def test_partition_by_shard_excludes_padding_and_preserves_order(self) -> None:
        records = [
            {"sample_id": "b", "tray_index": 2, "shard_id": "seg-1", "event_ts_ms": 11_000, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0},
            {"sample_id": "a", "tray_index": 1, "shard_id": "seg-0", "event_ts_ms": 11_000, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0},
            {"sample_id": "pad", "tray_index": -1, "shard_id": "seg-0", "event_ts_ms": 11_000, "tray_dp_kpa": 0.0, "argon_purity_pct": 0.0, "is_padding": True},
        ]
        env = ingest_and_chunk("b-shard", records, self.window, "v1", micro_batch_size=4)
        shards = partition_by_shard(env.micro_batches[0].samples)
        self.assertEqual(list(shards.keys()), ["seg-0", "seg-1"])
        self.assertEqual(len(shards["seg-0"]), 1)
        self.assertEqual(shards["seg-0"][0].sample_id, "a")

    def test_missing_sample_id_raises_intake_validation_error(self) -> None:
        with self.assertRaises(IntakeValidationError):
            ingest_and_chunk("b-bad", [{"tray_index": 1}], self.window, "v1")


if __name__ == "__main__":
    unittest.main()
