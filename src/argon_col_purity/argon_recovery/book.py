"""SQLite recovery book: incidents, segment verdicts, vouchers, warnings.

The book shares the WAL connection of :class:`AsuCheckpointLedger` so the
recovery ledger and the versioned rule ledger commit in the same database and
transaction discipline.  Every recovery execution is keyed by
``recovery:<incident_id>:canonical`` in both books; reruns return the stored
report/receipt and never insert a second accounting or warning set.
"""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from argon_col_purity.asu_ckpt_wal.service import AsuCheckpointLedger

from .contracts import RecoveryReport, SegmentAssessment, VoucherReplayEvidence

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS recovery_incidents (
  incident_id TEXT PRIMARY KEY,
  request_digest TEXT NOT NULL,
  strategy TEXT NOT NULL,
  status TEXT NOT NULL,
  rule_version TEXT NOT NULL,
  base_revision INTEGER NOT NULL,
  recovery_revision INTEGER,
  recovered_weights_json TEXT NOT NULL,
  recovered_bias REAL NOT NULL,
  recovered_step_count INTEGER NOT NULL,
  equivalence_delta REAL NOT NULL,
  report_json TEXT NOT NULL,
  created_at_ms INTEGER NOT NULL,
  completed_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recovery_segments (
  incident_id TEXT NOT NULL,
  segment_id TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  role_hint TEXT NOT NULL,
  source_batch_id TEXT,
  source_idempotency_key TEXT,
  health TEXT NOT NULL,
  decision TEXT NOT NULL,
  reasons_json TEXT NOT NULL,
  record_count INTEGER NOT NULL,
  accepted_count INTEGER NOT NULL,
  valid_count INTEGER NOT NULL,
  sentinel_count INTEGER NOT NULL,
  rejected_late INTEGER NOT NULL,
  drift_bias_residual_pct REAL,
  drift_trend_pct_per_hour REAL,
  comparability_distance REAL,
  fingerprint_json TEXT NOT NULL,
  payload_digest TEXT NOT NULL,
  ledger_frozen INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (incident_id, segment_id)
);
CREATE TABLE IF NOT EXISTS recovery_vouchers (
  idempotency_key TEXT PRIMARY KEY,
  incident_id TEXT NOT NULL,
  scope TEXT NOT NULL,
  segment_id TEXT,
  payload_digest TEXT NOT NULL,
  main_revision INTEGER,
  receipt_json TEXT NOT NULL,
  created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recovery_warnings (
  warning_id TEXT PRIMARY KEY,
  incident_id TEXT NOT NULL,
  segment_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  tray_index INTEGER NOT NULL,
  shard_id TEXT NOT NULL,
  event_ts_ms INTEGER NOT NULL,
  risk_score REAL NOT NULL,
  level TEXT NOT NULL,
  basis TEXT NOT NULL,
  features_json TEXT NOT NULL,
  reasons_json TEXT NOT NULL,
  created_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_recovery_warnings_inc_segment ON recovery_warnings(incident_id, segment_id);
CREATE INDEX IF NOT EXISTS idx_recovery_warnings_level ON recovery_warnings(incident_id, level);
CREATE TABLE IF NOT EXISTS recovery_audit (
  entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
  incident_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  summary_json TEXT NOT NULL,
  created_at_ms INTEGER NOT NULL
);
"""


class RecoveryBook:
    """Durable, idempotent recovery ledger and warning store."""

    def __init__(self, ledger: AsuCheckpointLedger) -> None:
        self.ledger = ledger
        self.conn = ledger.connection
        self.conn.executescript(_SCHEMA_SQL)

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    # -- incident / report -----------------------------------------------------

    def get_completed_report(self, incident_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT request_digest, report_json, status FROM recovery_incidents WHERE incident_id = ?",
            (incident_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "request_digest": str(row["request_digest"]),
            "status": str(row["status"]),
            "report": json.loads(row["report_json"]),
        }

    def list_incidents(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT incident_id, request_digest, strategy, status, rule_version, "
            "base_revision, recovery_revision, recovered_step_count, equivalence_delta, "
            "created_at_ms, completed_at_ms FROM recovery_incidents ORDER BY completed_at_ms DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_completed(
        self,
        report: RecoveryReport,
        assessments: Sequence[SegmentAssessment],
        receipt_dict: dict[str, Any],
        idempotency_key: str,
    ) -> None:
        """Atomically persist the report, segment verdicts, voucher and warnings."""
        report_dict = report.to_dict()
        ts = self._now_ms()

        def _save() -> None:
            self.conn.execute(
                "INSERT OR REPLACE INTO recovery_incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    report.incident_id,
                    report.request_digest,
                    report.plan.strategy,
                    "COMPLETED",
                    report.model.rule_version,
                    report.model.base_revision,
                    report.ledger_receipt.revision,
                    json.dumps(list(report.model.weights), sort_keys=True),
                    report.model.bias,
                    report.model.step_count,
                    report.model.equivalence_delta,
                    json.dumps(report_dict, sort_keys=True),
                    report.created_at_ms,
                    ts,
                ),
            )
            self.conn.execute("DELETE FROM recovery_segments WHERE incident_id = ?", (report.incident_id,))
            self.conn.executemany(
                """INSERT INTO recovery_segments (
                    incident_id, segment_id, ordinal, role_hint, source_batch_id,
                    source_idempotency_key, health, decision, reasons_json, record_count,
                    accepted_count, valid_count, sentinel_count, rejected_late,
                    drift_bias_residual_pct, drift_trend_pct_per_hour,
                    comparability_distance, fingerprint_json, payload_digest, ledger_frozen
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        report.incident_id,
                        a.segment_id,
                        a.ordinal,
                        a.role_hint,
                        a.source_batch_id,
                        a.source_idempotency_key,
                        a.health,
                        a.decision,
                        json.dumps(list(a.reasons), ensure_ascii=False),
                        a.record_count,
                        a.accepted_count,
                        a.valid_count,
                        a.sentinel_count,
                        a.rejected_late,
                        a.drift_bias_residual_pct,
                        a.drift_trend_pct_per_hour,
                        a.comparability_distance,
                        json.dumps(a.fingerprint, sort_keys=True),
                        a.payload_digest,
                        1 if a.ledger_frozen else 0,
                    )
                    for a in assessments
                ],
            )

            self.conn.execute("DELETE FROM recovery_warnings WHERE incident_id = ?", (report.incident_id,))
            self.conn.executemany(
                """INSERT INTO recovery_warnings (
                    warning_id, incident_id, segment_id, sample_id, tray_index, shard_id,
                    event_ts_ms, risk_score, level, basis, features_json, reasons_json, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        w.warning_id,
                        w.incident_id,
                        w.segment_id,
                        w.sample_id,
                        w.tray_index,
                        w.shard_id,
                        w.event_ts_ms,
                        w.risk_score,
                        w.level,
                        w.basis,
                        json.dumps(list(w.features)),
                        json.dumps(list(w.reasons), ensure_ascii=False),
                        ts,
                    )
                    for w in report.warnings.warnings
                ],
            )

            self.conn.execute(
                "INSERT OR IGNORE INTO recovery_vouchers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    idempotency_key,
                    report.incident_id,
                    "canonical",
                    None,
                    report.request_digest,
                    report.ledger_receipt.revision,
                    json.dumps(receipt_dict, sort_keys=True),
                    ts,
                ),
            )
            self.conn.execute(
                "INSERT INTO recovery_audit(incident_id, event_type, summary_json, created_at_ms) VALUES (?, ?, ?, ?)",
                (
                    report.incident_id,
                    "RECOVERY_COMMITTED",
                    json.dumps(
                        {
                            "strategy": report.plan.strategy,
                            "admitted": list(report.plan.admitted_segment_ids),
                            "isolated": list(report.plan.isolated_segment_ids),
                            "revision": report.ledger_receipt.revision,
                            "equivalence_delta": report.model.equivalence_delta,
                            "warnings": len(report.warnings.warnings),
                            "deduplicated": report.deduplicated,
                        },
                        sort_keys=True,
                    ),
                    ts,
                ),
            )

        self.ledger.run_transaction(_save)

    def add_voucher_replay_evidence(self, evidence: Sequence[VoucherReplayEvidence]) -> None:
        ts = self._now_ms()

        def _insert() -> None:
            for ev in evidence:
                if ev.idempotency_key:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO recovery_vouchers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            f"old:{ev.idempotency_key}",
                            "",
                            "old_voucher_replay",
                            ev.segment_id,
                            ev.idempotency_key,
                            ev.original_revision,
                            json.dumps(ev.to_dict(), sort_keys=True),
                            ts,
                        ),
                    )

        self.ledger.run_transaction(_insert)

    def list_warnings(
        self,
        incident_id: str,
        segment_id: str | None = None,
        level: str | None = None,
        limit: int = 5000,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM recovery_warnings WHERE incident_id = ?"
        params: list[Any] = [incident_id]
        if segment_id:
            sql += " AND segment_id = ?"
            params.append(segment_id)
        if level:
            sql += " AND level = ?"
            params.append(level)
        sql += " ORDER BY event_ts_ms ASC, warning_id ASC LIMIT ?"
        params.append(max(1, min(int(limit), 5000)))
        rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "warning_id": r["warning_id"],
                "incident_id": r["incident_id"],
                "segment_id": r["segment_id"],
                "sample_id": r["sample_id"],
                "tray_index": r["tray_index"],
                "shard_id": r["shard_id"],
                "event_ts_ms": r["event_ts_ms"],
                "risk_score": r["risk_score"],
                "level": r["level"],
                "basis": r["basis"],
                "features": json.loads(r["features_json"]),
                "reasons": json.loads(r["reasons_json"]),
            }
            for r in rows
        ]

    def list_segment_verdicts(self, incident_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM recovery_segments WHERE incident_id = ? ORDER BY ordinal ASC",
            (incident_id,),
        ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["reasons"] = json.loads(r["reasons_json"])
            item["fingerprint"] = json.loads(r["fingerprint_json"])
            item["ledger_frozen"] = bool(r["ledger_frozen"])
            item.pop("reasons_json", None)
            item.pop("fingerprint_json", None)
            result.append(item)
        return result

    def list_audit(self, incident_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if incident_id:
            rows = self.conn.execute(
                "SELECT * FROM recovery_audit WHERE incident_id = ? ORDER BY entry_id DESC LIMIT ?",
                (incident_id, int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM recovery_audit ORDER BY entry_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [
            {
                "entry_id": int(r["entry_id"]),
                "incident_id": r["incident_id"],
                "event_type": r["event_type"],
                "summary": json.loads(r["summary_json"]),
                "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]

    def count_warnings(self, incident_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM recovery_warnings WHERE incident_id = ?", (incident_id,)
        ).fetchone()
        return int(row["cnt"])
