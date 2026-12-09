import tempfile
import unittest
from pathlib import Path

from argon_col_purity.asu_ckpt_wal import (
    AsuCheckpointLedger,
    CommitBatchRequest,
    DistillPolicySnapshot,
    FrozenBatchError,
    IdempotencyMismatchError,
    PolicyVersionError,
    RevisionConflictError,
)


class TestAsuCkptWal(unittest.TestCase):
    def test_wal_file_mode_and_bootstrap_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "argon_wal.sqlite3"
            ledger = AsuCheckpointLedger(db_path)
            try:
                state = ledger.initialize_defaults(DistillPolicySnapshot(rule_version="v1"))
                mode = ledger._conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
                self.assertEqual(state.revision, 0)
                self.assertEqual(state.active_policy.rule_version, "v1")
            finally:
                ledger.close()

    def test_idempotent_commit_replay_returns_cached_receipt(self) -> None:
        ledger = AsuCheckpointLedger(":memory:")
        try:
            ledger.initialize_defaults(DistillPolicySnapshot(rule_version="v1"))
            req = CommitBatchRequest(
                batch_id="batch-1",
                idempotency_key="idem-1",
                expected_revision=0,
                rule_version="v1",
                payload_digest="digest-abc",
                new_weights=(0.3, -0.35, 0.2),
                new_bias=-0.04,
                new_step_count=1,
                summary_json='{"ok": true}',
            )
            first = ledger.commit_checkpoint(req)
            replay = ledger.commit_checkpoint(req)
            self.assertFalse(first.deduplicated)
            self.assertTrue(replay.deduplicated)
            self.assertEqual(replay.revision, first.revision)
            self.assertEqual(ledger.get_state().revision, 1)
        finally:
            ledger.close()

    def test_idempotency_key_conflict_on_different_digest(self) -> None:
        ledger = AsuCheckpointLedger(":memory:")
        try:
            ledger.initialize_defaults(DistillPolicySnapshot(rule_version="v1"))
            req1 = CommitBatchRequest("b1", "idem-x", 0, "v1", "digest-1", (0.1, 0.2, 0.3), 0.0, 1, "{}")
            req2 = CommitBatchRequest("b1", "idem-x", 0, "v1", "digest-2", (0.2, 0.2, 0.3), 0.0, 1, "{}")
            ledger.commit_checkpoint(req1)
            with self.assertRaises(IdempotencyMismatchError):
                ledger.commit_checkpoint(req2)
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        ledger = AsuCheckpointLedger(":memory:")
        try:
            ledger.initialize_defaults(DistillPolicySnapshot(rule_version="v1"))
            ledger.commit_checkpoint(
                CommitBatchRequest("b1", "k1", 0, "v1", "d1", (0.1, 0.2, 0.3), 0.0, 1, "{}")
            )
            with self.assertRaises(RevisionConflictError):
                ledger.commit_checkpoint(
                    CommitBatchRequest("b2", "k2", 0, "v1", "d2", (0.2, 0.2, 0.3), 0.0, 2, "{}")
                )
        finally:
            ledger.close()

    def test_policy_publish_blocks_old_rule_version_commits(self) -> None:
        ledger = AsuCheckpointLedger(":memory:")
        try:
            ledger.initialize_defaults(DistillPolicySnapshot(rule_version="v1"))
            ledger.publish_policy(DistillPolicySnapshot(rule_version="v2", learning_rate=0.02), expected_revision=0)
            with self.assertRaises(PolicyVersionError):
                ledger.commit_checkpoint(
                    CommitBatchRequest("b1", "k1", 1, "v1", "d1", (0.1, 0.2, 0.3), 0.0, 1, "{}")
                )
        finally:
            ledger.close()

    def test_rollback_and_retraction_freeze_superseded_batches(self) -> None:
        ledger = AsuCheckpointLedger(":memory:")
        try:
            ledger.initialize_defaults(DistillPolicySnapshot(rule_version="v1"), (0.2, -0.4, 0.1), -0.05)
            r1 = ledger.commit_checkpoint(
                CommitBatchRequest("b-good", "k1", 0, "v1", "d1", (0.3, -0.3, 0.15), -0.02, 1, "{}")
            )
            ledger.commit_checkpoint(
                CommitBatchRequest("b-bad", "k2", r1.revision, "v1", "d2", (0.9, -0.9, 0.9), 0.5, 2, "{}")
            )
            outcome = ledger.rollback_to_revision(r1.revision, reason="retract_bad_tray", retract_batch_id="b-bad")
            self.assertIn("b-bad", outcome.frozen_batch_ids)
            self.assertEqual(outcome.weights, (0.3, -0.3, 0.15))
            self.assertTrue(ledger.is_batch_frozen("b-bad"))
            with self.assertRaises(FrozenBatchError):
                ledger.commit_checkpoint(
                    CommitBatchRequest("b-bad", "k3", outcome.new_revision, "v1", "d3", (0.5, 0.0, 0.0), 0.0, 2, "{}")
                )
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
