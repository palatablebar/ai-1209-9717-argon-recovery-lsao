from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .asu_ckpt_wal import (
    FrozenBatchError,
    IdempotencyMismatchError,
    LedgerError,
    PolicyVersionError,
    RevisionConflictError,
)
from .cryo_tray_intake import IntakeValidationError, WindowBoundaryError, WindowBounds
from .tray_audit_view import ArgonColumnPipeline

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active ledger revision"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/argon/state", "summary": "Inspect active policy, model weights, and frozen batches"},
    {"method": "POST", "path": "/api/v1/argon/batches", "summary": "Ingest and reconcile a cryogenic argon tray batch"},
    {"method": "POST", "path": "/api/v1/argon/policies/rollback", "summary": "Rollback policy revision or retract batch"},
    {"method": "GET", "path": "/api/v1/argon/audit", "summary": "Fetch pre/post parity reconciliation audit trail"},
)


class ArgonHttpDispatcher:
    """Stateless HTTP route dispatcher backed by ArgonColumnPipeline."""

    def __init__(self, pipeline: ArgonColumnPipeline) -> None:
        self.pipeline = pipeline

    def handle_request(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self.pipeline.get_state()
            return HTTPStatus.OK.value, {
                "status": "ok",
                "package": "argon_col_purity",
                "revision": state.revision,
                "rule_version": state.active_policy.rule_version,
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK.value, {"routes": list(ROUTES_CATALOG)}

        if upper_method == "GET" and path == "/api/v1/argon/state":
            state = self.pipeline.get_state()
            return HTTPStatus.OK.value, {
                "revision": state.revision,
                "rule_version": state.active_policy.rule_version,
                "active_policy": state.active_policy.to_dict(),
                "weights": list(state.weights),
                "bias": state.bias,
                "step_count": state.step_count,
                "frozen_batches": list(state.frozen_batches),
                "commit_count": state.commit_count,
            }

        if upper_method == "GET" and path == "/api/v1/argon/audit":
            limit = int(query.get("limit", ["50"])[0])
            audit = self.pipeline.get_audit_view(limit=max(1, min(limit, 500)))
            return HTTPStatus.OK.value, audit.to_dict()

        if upper_method == "POST" and path == "/api/v1/argon/batches":
            return self._handle_post_batch(body_bytes)

        if upper_method == "POST" and path == "/api/v1/argon/policies/rollback":
            return self._handle_post_rollback(body_bytes)

        return HTTPStatus.NOT_FOUND.value, {
            "error": "not_found",
            "method": upper_method,
            "path": path,
        }

    def _parse_json_body(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _handle_post_batch(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json_body(body_bytes)
            batch_id = str(payload.get("batch_id", "")).strip()
            if not batch_id:
                return HTTPStatus.BAD_REQUEST.value, {"error": "missing_batch_id"}
            records = payload.get("records", [])
            if not isinstance(records, list):
                return HTTPStatus.BAD_REQUEST.value, {"error": "records_must_be_list"}

            state = self.pipeline.get_state()
            win_start = int(payload.get("window_start_ms", 0))
            win_end = int(payload.get("window_end_ms", 10_000_000_000))
            late_grace = int(payload.get("late_grace_ms", state.active_policy.late_grace_ms))
            window = WindowBounds(
                window_start_ms=win_start,
                window_end_ms=win_end,
                late_grace_ms=late_grace,
                strict_future=bool(payload.get("strict_future", True)),
            )
            expected_rev = payload.get("expected_revision")
            rule_version = payload.get("rule_version")
            summary = self.pipeline.process_batch(
                batch_id=batch_id,
                raw_records=records,
                window=window,
                expected_revision=int(expected_rev) if expected_rev is not None else None,
                rule_version=str(rule_version) if rule_version is not None else None,
                micro_batch_size=int(payload.get("batch_size", 8)),
                pad_to_batch_size=bool(payload.get("pad_to_batch_size", False)),
                idempotency_key=str(payload["idempotency_key"]) if payload.get("idempotency_key") else None,
            )
            code = HTTPStatus.UNPROCESSABLE_ENTITY.value if summary.status == "HELD" else HTTPStatus.OK.value
            return code, summary.to_dict()
        except (json.JSONDecodeError, ValueError) as exc:
            if isinstance(exc, (WindowBoundaryError, IntakeValidationError)):
                return HTTPStatus.UNPROCESSABLE_ENTITY.value, {"error": "intake_validation_error", "detail": str(exc)}
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_request", "detail": str(exc)}
        except (FrozenBatchError, RevisionConflictError, PolicyVersionError, IdempotencyMismatchError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": "ledger_conflict", "detail": str(exc)}

    def _handle_post_rollback(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json_body(body_bytes)
            if "target_revision" not in payload:
                return HTTPStatus.BAD_REQUEST.value, {"error": "missing_target_revision"}
            target_revision = int(payload["target_revision"])
            reason = str(payload.get("reason", "api_rollback"))
            retract_id = payload.get("retract_batch_id")
            outcome = self.pipeline.rollback_policy(
                target_revision=target_revision,
                reason=reason,
                retract_batch_id=str(retract_id) if retract_id else None,
            )
            return HTTPStatus.OK.value, {
                "restored_revision": outcome.restored_revision,
                "new_revision": outcome.new_revision,
                "restored_rule_version": outcome.restored_rule_version,
                "frozen_batch_ids": list(outcome.frozen_batch_ids),
                "weights": list(outcome.weights),
                "bias": outcome.bias,
            }
        except (json.JSONDecodeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_request", "detail": str(exc)}
        except LedgerError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rollback_target_not_found", "detail": str(exc)}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path = ":memory:",
    config_path: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, ArgonHttpDispatcher, ArgonColumnPipeline]:
    """Create a ThreadingHTTPServer bound to ArgonHttpDispatcher."""
    pipeline = ArgonColumnPipeline(db_path=db_path, config_path=config_path)
    dispatcher = ArgonHttpDispatcher(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status_code, payload = dispatcher.handle_request(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, dispatcher, pipeline
