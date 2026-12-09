import unittest

from argon_col_purity.argon_replay_bench import generate_synthetic_argon_records
from argon_col_purity.asu_ckpt_wal import (
    DistillPolicySnapshot,
    FrozenBatchError,
    PolicyVersionError,
    RevisionConflictError,
)
from argon_col_purity.cryo_tray_intake import WindowBounds
from argon_col_purity.tray_audit_view import ArgonColumnPipeline


class TestTrayAuditView(unittest.TestCase):
    def setUp(self) -> None:
        self.window = WindowBounds(window_start_ms=1_000_000, window_end_ms=1_100_000, late_grace_ms=5_000)

    def test_end_to_end_pipeline_commits_and_logs_audit(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            records = generate_synthetic_argon_records(12, self.window, seed=3)
            summary = pipe.process_batch("b-e2e", records, self.window, micro_batch_size=4, pad_to_batch_size=True)
            self.assertEqual(summary.status, "COMMITTED")
            self.assertLessEqual(summary.parity_delta, 1e-12)
            self.assertEqual(summary.valid_records, 12)
            self.assertEqual(summary.padded_records, 0)
            audit = pipe.get_audit_view()
            self.assertEqual(audit.revision, summary.committed_revision)
            self.assertGreaterEqual(len(audit.recent_audits), 1)
        finally:
            pipe.close()

    def test_stale_rule_version_blocks_commit_without_mutating_state(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            before = pipe.get_state()
            records = generate_synthetic_argon_records(6, self.window, seed=5)
            with self.assertRaises(PolicyVersionError):
                pipe.process_batch("b-stale", records, self.window, rule_version="legacy-v0")
            after = pipe.get_state()
            self.assertEqual(before.revision, after.revision)
            self.assertEqual(before.weights, after.weights)
        finally:
            pipe.close()

    def test_stale_expected_revision_raises_conflict(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            records = generate_synthetic_argon_records(8, self.window, seed=8)
            pipe.process_batch("b1", records[:4], self.window, expected_revision=0)
            with self.assertRaises(RevisionConflictError):
                pipe.process_batch("b2", records[4:], self.window, expected_revision=0)
        finally:
            pipe.close()

    def test_policy_update_propagates_to_subsequent_batches(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            new_policy = DistillPolicySnapshot(rule_version="asu-crude-argon-v2", learning_rate=0.02)
            state = pipe.publish_policy(new_policy, expected_revision=0)
            self.assertEqual(state.active_policy.rule_version, "asu-crude-argon-v2")
            records = generate_synthetic_argon_records(6, self.window, seed=12)
            summary = pipe.process_batch("b-v2", records, self.window, expected_revision=state.revision)
            self.assertEqual(summary.rule_version, "asu-crude-argon-v2")
        finally:
            pipe.close()

    def test_rollback_freezes_superseded_batch_and_blocks_replay(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            records = generate_synthetic_argon_records(10, self.window, seed=21)
            s1 = pipe.process_batch("batch-1", records[:5], self.window)
            pipe.process_batch("batch-2", records[5:], self.window)
            outcome = pipe.rollback_policy(s1.committed_revision, reason="choke_drift_retract", retract_batch_id="batch-2")
            self.assertIn("batch-2", outcome.frozen_batch_ids)
            with self.assertRaises(FrozenBatchError):
                pipe.process_batch("batch-2", records[5:], self.window)
            audit = pipe.get_audit_view()
            self.assertIn("batch-2", audit.frozen_batches)
            self.assertEqual(audit.weights, s1.next_weights)
        finally:
            pipe.close()

    def test_idempotent_batch_replay_returns_deduplicated_summary(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            records = generate_synthetic_argon_records(6, self.window, seed=31)
            s1 = pipe.process_batch("b-idem", records, self.window, expected_revision=0, idempotency_key="key-001")
            s2 = pipe.process_batch("b-idem", records, self.window, expected_revision=0, idempotency_key="key-001")
            self.assertFalse(s1.deduplicated)
            self.assertTrue(s2.deduplicated)
            self.assertEqual(s1.committed_revision, s2.committed_revision)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
