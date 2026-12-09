from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .contracts import (
    CheckpointRecord,
    CommitBatchRequest,
    CommitReceipt,
    DistillPolicySnapshot,
    FrozenBatchError,
    IdempotencyMismatchError,
    LedgerError,
    LedgerStateView,
    PolicyVersionError,
    RevisionConflictError,
    RollbackOutcome,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS policy_versions (rule_version TEXT PRIMARY KEY, policy_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS ledger_meta (singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), current_revision INTEGER NOT NULL, active_rule_version TEXT NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoint_snapshots (revision INTEGER PRIMARY KEY, rule_version TEXT NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, batch_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, payload_digest TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS batch_commits (idempotency_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, revision INTEGER NOT NULL, rule_version TEXT NOT NULL, payload_digest TEXT NOT NULL, receipt_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS frozen_batches (batch_id TEXT PRIMARY KEY, frozen_at_revision INTEGER NOT NULL, reason TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS audit_entries (entry_id INTEGER PRIMARY KEY AUTOINCREMENT, revision INTEGER NOT NULL, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, event_type TEXT NOT NULL, summary_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
"""


def load_default_policy(config_path: str | Path | None = None) -> tuple[DistillPolicySnapshot, tuple[float, ...], float]:
    """Load default distillation policy and initial model parameters."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8")) if (config_path and Path(config_path).is_file()) else {}
    policy_keys = {f for f in DistillPolicySnapshot.__dataclass_fields__}
    kwargs = {k: v for k, v in raw.items() if k in policy_keys}
    policy = DistillPolicySnapshot(rule_version=str(kwargs.pop("rule_version", "asu-crude-argon-v1")), **kwargs)
    weights = tuple(float(x) for x in raw.get("initial_weights", (0.25, -0.40, 0.15)))
    return policy, weights, float(raw.get("initial_bias", -0.05))


class AsuCheckpointLedger:
    """SQLite WAL version ledger, checkpoint store, and rollback freezer."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    @property
    def connection(self) -> sqlite3.Connection:
        """Shared SQLite connection used by companion recovery books."""
        return self._conn

    def run_transaction(self, fn):
        """Run ``fn`` inside the same BEGIN IMMEDIATE transaction discipline."""
        return self._run_tx(fn)

    def get_commit_receipt_by_key(self, idempotency_key: str) -> CommitReceipt | None:
        """Return the cached receipt for an old voucher without digest enforcement.

        Used by recovery replay evidence: rerunning an old voucher must observe
        the original posting instead of creating a second ledger entry.
        """
        row = self._conn.execute(
            "SELECT payload_digest, receipt_json FROM batch_commits WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        cached = json.loads(row["receipt_json"])
        return CommitReceipt(
            committed=bool(cached["committed"]), deduplicated=True,
            revision=int(cached["revision"]), rule_version=str(cached["rule_version"]),
            batch_id=str(cached["batch_id"]), status=str(cached["status"]),
            weights=tuple(float(x) for x in cached["weights"]),
            bias=float(cached["bias"]), step_count=int(cached["step_count"]),
        )

    def _run_tx(self, fn):
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            res = fn()
            self._conn.execute("COMMIT")
            return res
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _insert_snapshot(self, rev: int, ver: str, w_json: str, bias: float, step: int, bid: str, ikey: str, dig: str, status: str, ts: int) -> None:
        self._conn.execute(
            "INSERT INTO checkpoint_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rev, ver, w_json, float(bias), int(step), bid, ikey, dig, status, ts),
        )

    def initialize_defaults(
        self,
        policy: DistillPolicySnapshot,
        initial_weights: tuple[float, ...] = (0.25, -0.40, 0.15),
        initial_bias: float = -0.05,
    ) -> LedgerStateView:
        def _init() -> None:
            if self._conn.execute("SELECT 1 FROM ledger_meta WHERE singleton_id = 1").fetchone() is not None:
                return
            ts = self._now_ms()
            w_json = json.dumps(list(initial_weights))
            self._conn.execute(
                "INSERT OR IGNORE INTO policy_versions VALUES (?, ?, ?)",
                (policy.rule_version, json.dumps(policy.to_dict(), sort_keys=True), ts),
            )
            self._conn.execute(
                "INSERT INTO ledger_meta VALUES (1, 0, ?, ?, ?, 0)",
                (policy.rule_version, w_json, float(initial_bias)),
            )
            self._insert_snapshot(0, policy.rule_version, w_json, initial_bias, 0, "__bootstrap__", "__bootstrap__", "__bootstrap__", "ACTIVE", ts)

        self._run_tx(_init)
        return self.get_state()

    def publish_policy(self, policy: DistillPolicySnapshot, expected_revision: int) -> LedgerStateView:
        def _pub() -> None:
            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE singleton_id = 1").fetchone()
            if meta is None:
                raise LedgerError("Ledger is not initialized")
            cur_rev = int(meta["current_revision"])
            if cur_rev != expected_revision:
                raise RevisionConflictError(f"Expected revision {expected_revision}, actual {cur_rev}")
            new_rev, ts = cur_rev + 1, self._now_ms()
            self._conn.execute(
                "INSERT OR REPLACE INTO policy_versions VALUES (?, ?, ?)",
                (policy.rule_version, json.dumps(policy.to_dict(), sort_keys=True), ts),
            )
            self._conn.execute(
                "UPDATE ledger_meta SET current_revision = ?, active_rule_version = ? WHERE singleton_id = 1",
                (new_rev, policy.rule_version),
            )
            self._insert_snapshot(
                new_rev, policy.rule_version, meta["weights_json"], float(meta["bias"]),
                int(meta["step_count"]), "__policy_publish__", f"policy:{policy.rule_version}:{new_rev}",
                f"policy:{policy.rule_version}", "POLICY_UPDATED", ts,
            )

        self._run_tx(_pub)
        return self.get_state()

    def get_policy(self, rule_version: str) -> DistillPolicySnapshot:
        row = self._conn.execute("SELECT policy_json FROM policy_versions WHERE rule_version = ?", (rule_version,)).fetchone()
        if row is None:
            raise PolicyVersionError(f"Unknown rule_version: {rule_version}")
        return DistillPolicySnapshot(**json.loads(row["policy_json"]))

    def get_state(self) -> LedgerStateView:
        meta = self._conn.execute("SELECT * FROM ledger_meta WHERE singleton_id = 1").fetchone()
        if meta is None:
            raise LedgerError("Ledger is not initialized")
        frozen_rows = self._conn.execute("SELECT batch_id FROM frozen_batches ORDER BY batch_id ASC").fetchall()
        cnt_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM batch_commits").fetchone()
        return LedgerStateView(
            revision=int(meta["current_revision"]),
            active_policy=self.get_policy(meta["active_rule_version"]),
            weights=tuple(float(x) for x in json.loads(meta["weights_json"])),
            bias=float(meta["bias"]),
            step_count=int(meta["step_count"]),
            frozen_batches=tuple(str(r["batch_id"]) for r in frozen_rows),
            commit_count=int(cnt_row["cnt"]) if cnt_row else 0,
        )

    def is_batch_frozen(self, batch_id: str) -> bool:
        return self._conn.execute("SELECT 1 FROM frozen_batches WHERE batch_id = ?", (batch_id,)).fetchone() is not None

    def lookup_idempotency(self, idempotency_key: str, payload_digest: str) -> CommitReceipt | None:
        row = self._conn.execute(
            "SELECT payload_digest, receipt_json FROM batch_commits WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        if row["payload_digest"] != payload_digest:
            raise IdempotencyMismatchError(f"Idempotency key {idempotency_key} reused with conflicting digest")
        cached = json.loads(row["receipt_json"])
        return CommitReceipt(
            committed=bool(cached["committed"]), deduplicated=True,
            revision=int(cached["revision"]), rule_version=str(cached["rule_version"]),
            batch_id=str(cached["batch_id"]), status=str(cached["status"]),
            weights=tuple(float(x) for x in cached["weights"]),
            bias=float(cached["bias"]), step_count=int(cached["step_count"]),
        )

    def commit_checkpoint(self, req: CommitBatchRequest) -> CommitReceipt:
        def _commit() -> CommitReceipt:
            frozen = self._conn.execute("SELECT reason FROM frozen_batches WHERE batch_id = ?", (req.batch_id,)).fetchone()
            if frozen is not None:
                raise FrozenBatchError(f"Batch {req.batch_id} is frozen: {frozen['reason']}")
            cached = self.lookup_idempotency(req.idempotency_key, req.payload_digest)
            if cached is not None:
                return cached
            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE singleton_id = 1").fetchone()
            if meta is None:
                raise LedgerError("Ledger is not initialized")
            cur_rev, active_ver = int(meta["current_revision"]), str(meta["active_rule_version"])
            if req.rule_version != active_ver:
                raise PolicyVersionError(f"Stale rule_version {req.rule_version}; active is {active_ver}")
            if req.expected_revision != cur_rev:
                raise RevisionConflictError(f"Optimistic lock conflict: expected {req.expected_revision}, actual {cur_rev}")

            new_rev, ts = cur_rev + 1, self._now_ms()
            w_json = json.dumps(list(req.new_weights))
            self._conn.execute(
                "UPDATE ledger_meta SET current_revision = ?, weights_json = ?, bias = ?, step_count = ? WHERE singleton_id = 1",
                (new_rev, w_json, float(req.new_bias), int(req.new_step_count)),
            )
            self._insert_snapshot(
                new_rev, req.rule_version, w_json, req.new_bias, req.new_step_count,
                req.batch_id, req.idempotency_key, req.payload_digest, req.status, ts,
            )
            receipt_dict = {
                "committed": True, "deduplicated": False, "revision": new_rev,
                "rule_version": req.rule_version, "batch_id": req.batch_id, "status": req.status,
                "weights": list(req.new_weights), "bias": req.new_bias, "step_count": req.new_step_count,
            }
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?)",
                (req.idempotency_key, req.batch_id, new_rev, req.rule_version, req.payload_digest, json.dumps(receipt_dict, sort_keys=True), ts),
            )
            self._conn.execute(
                "INSERT INTO audit_entries(revision, batch_id, rule_version, event_type, summary_json, created_at_ms) VALUES (?, ?, ?, 'COMMIT', ?, ?)",
                (new_rev, req.batch_id, req.rule_version, req.summary_json, ts),
            )
            return CommitReceipt(
                committed=True, deduplicated=False, revision=new_rev, rule_version=req.rule_version,
                batch_id=req.batch_id, status=req.status, weights=req.new_weights,
                bias=req.new_bias, step_count=req.new_step_count,
            )

        return self._run_tx(_commit)

    def rollback_to_revision(self, target_revision: int, reason: str = "operator_rollback", retract_batch_id: str | None = None) -> RollbackOutcome:
        def _rb() -> RollbackOutcome:
            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE singleton_id = 1").fetchone()
            target = self._conn.execute("SELECT * FROM checkpoint_snapshots WHERE revision = ?", (target_revision,)).fetchone()
            if meta is None or target is None:
                raise LedgerError(f"Checkpoint revision {target_revision} does not exist")
            cur_rev, ts = int(meta["current_revision"]), self._now_ms()
            superseded = self._conn.execute(
                "SELECT DISTINCT batch_id FROM checkpoint_snapshots WHERE revision > ? AND batch_id NOT LIKE '\\_\\_%' ESCAPE '\\'",
                (target_revision,),
            ).fetchall()
            frozen_ids = {str(r["batch_id"]) for r in superseded}
            if retract_batch_id:
                frozen_ids.add(retract_batch_id)
            for bid in sorted(frozen_ids):
                self._conn.execute(
                    "INSERT OR REPLACE INTO frozen_batches VALUES (?, ?, ?, ?)",
                    (bid, cur_rev, reason if bid != retract_batch_id else f"retracted:{reason}", ts),
                )
            self._conn.execute("UPDATE checkpoint_snapshots SET status = 'SUPERSEDED_FROZEN' WHERE revision > ?", (target_revision,))
            new_rev = cur_rev + 1
            restored_ver, restored_bias, restored_step = str(target["rule_version"]), float(target["bias"]), int(target["step_count"])
            self._conn.execute(
                "UPDATE ledger_meta SET current_revision = ?, active_rule_version = ?, weights_json = ?, bias = ?, step_count = ? WHERE singleton_id = 1",
                (new_rev, restored_ver, target["weights_json"], restored_bias, restored_step),
            )
            self._insert_snapshot(
                new_rev, restored_ver, target["weights_json"], restored_bias, restored_step,
                "__rollback__", f"rollback:{target_revision}->{new_rev}", f"rollback:{reason}", "ROLLED_BACK", ts,
            )
            self._conn.execute(
                "INSERT INTO audit_entries(revision, batch_id, rule_version, event_type, summary_json, created_at_ms) VALUES (?, ?, ?, 'ROLLBACK', ?, ?)",
                (new_rev, retract_batch_id or "__rollback__", restored_ver, json.dumps({"target_revision": target_revision, "new_revision": new_rev, "reason": reason, "frozen_batches": sorted(frozen_ids)}, sort_keys=True), ts),
            )
            return RollbackOutcome(
                restored_revision=target_revision, new_revision=new_rev, restored_rule_version=restored_ver,
                frozen_batch_ids=tuple(sorted(frozen_ids)),
                weights=tuple(float(x) for x in json.loads(target["weights_json"])), bias=restored_bias,
            )

        return self._run_tx(_rb)

    def append_audit_entry(self, revision: int, batch_id: str, rule_version: str, event_type: str, summary: dict[str, object]) -> None:
        self._run_tx(
            lambda: self._conn.execute(
                "INSERT INTO audit_entries(revision, batch_id, rule_version, event_type, summary_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (revision, batch_id, rule_version, event_type, json.dumps(summary, sort_keys=True), self._now_ms()),
            )
        )

    def list_audit_entries(self, limit: int = 50) -> list[dict[str, object]]:
        rows = self._conn.execute("SELECT * FROM audit_entries ORDER BY entry_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            {
                "entry_id": int(r["entry_id"]), "revision": int(r["revision"]), "batch_id": str(r["batch_id"]),
                "rule_version": str(r["rule_version"]), "event_type": str(r["event_type"]),
                "summary": json.loads(r["summary_json"]), "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]

    def list_checkpoints(self, limit: int = 20) -> list[CheckpointRecord]:
        rows = self._conn.execute("SELECT * FROM checkpoint_snapshots ORDER BY revision DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            CheckpointRecord(
                revision=int(r["revision"]), rule_version=str(r["rule_version"]),
                weights=tuple(float(x) for x in json.loads(r["weights_json"])),
                bias=float(r["bias"]), step_count=int(r["step_count"]), batch_id=str(r["batch_id"]),
                idempotency_key=str(r["idempotency_key"]), payload_digest=str(r["payload_digest"]),
                status=str(r["status"]), created_at_ms=int(r["created_at_ms"]),
            )
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()
