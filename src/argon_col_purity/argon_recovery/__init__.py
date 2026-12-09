"""Incident recovery ledger and corrected tray choke warnings.

Public entry points::

    from argon_col_purity.argon_recovery import (
        RecoveryOrchestrator, RecoveryRequest, RecoveryConfig,
        run_recovery_demo, build_incident_scenario, measure_recovery_budget,
    )
"""

from .accounting import AccountingOutcome, PreparedSegment, SegmentContribution, prepare_segment, run_recovery_accounting
from .book import RecoveryBook

# Semantic alias: the RecoveryBook IS the durable recovery ledger.
RecoveryLedger = RecoveryBook
from .contracts import (
    DECISION_ADMIT,
    DECISION_ISOLATE,
    DECISION_REFERENCE,
    HEALTH_DRIFT,
    HEALTH_HEALTHY,
    HEALTH_REGIME_SHIFT,
    HEALTH_TRUSTED,
    LEVEL_ALARM,
    LEVEL_NORMAL,
    LEVEL_SENSOR_FAULT,
    LEVEL_WARNING,
    LEVEL_WATCH,
    STRATEGY_AUTO,
    STRATEGY_SEGMENT_STREAM,
    STRATEGY_TOWER,
    PerformanceBudget,
    RecoveryConfig,
    RecoveryIdempotencyMismatchError,
    RecoveryLedgerReceipt,
    RecoveryNoHealthySegmentError,
    RecoveryReport,
    RecoveryPlan,
    RecoveryRequest,
    RecoveryRequestError,
    RecoveryError,
    RecoveredModel,
    SegmentAssessment,
    SegmentInput,
    ShiftWarningSummary,
    TrayWarning,
    VoucherReplayEvidence,
    WarningReport,
    digest_request,
    hydrate_dataclass,
)
from .health import build_recovery_plan, classify_segment, fit_condition_model
from .scenario import (
    INCIDENT_ID,
    IncidentScenario,
    ScenarioShift,
    build_demo_request,
    build_incident_scenario,
    run_recovery_demo,
)
from .service import RecoveryOrchestrator, measure_recovery_budget
from .warnings import build_warning_report, reconcile_warning_reports, score_legacy_segment_warnings

__all__ = [
    # orchestration / demo
    "RecoveryOrchestrator",
    "RecoveryBook",
    "RecoveryLedger",
    "run_recovery_demo",
    "build_incident_scenario",
    "build_demo_request",
    "IncidentScenario",
    "ScenarioShift",
    "INCIDENT_ID",
    "measure_recovery_budget",
    # contracts
    "RecoveryRequest",
    "SegmentInput",
    "RecoveryConfig",
    "RecoveryPlan",
    "SegmentAssessment",
    "RecoveryReport",
    "RecoveredModel",
    "RecoveryLedgerReceipt",
    "PerformanceBudget",
    "TrayWarning",
    "ShiftWarningSummary",
    "WarningReport",
    "VoucherReplayEvidence",
    # enums / constants
    "STRATEGY_AUTO",
    "STRATEGY_SEGMENT_STREAM",
    "STRATEGY_TOWER",
    "HEALTH_TRUSTED",
    "HEALTH_HEALTHY",
    "HEALTH_REGIME_SHIFT",
    "HEALTH_DRIFT",
    "DECISION_REFERENCE",
    "DECISION_ADMIT",
    "DECISION_ISOLATE",
    "LEVEL_NORMAL",
    "LEVEL_WATCH",
    "LEVEL_WARNING",
    "LEVEL_ALARM",
    "LEVEL_SENSOR_FAULT",
    # errors
    "RecoveryError",
    "RecoveryRequestError",
    "RecoveryNoHealthySegmentError",
    "RecoveryIdempotencyMismatchError",
    # functions
    "digest_request",
    "hydrate_dataclass",
    "build_recovery_plan",
    "classify_segment",
    "fit_condition_model",
    "prepare_segment",
    "run_recovery_accounting",
    "AccountingOutcome",
    "PreparedSegment",
    "SegmentContribution",
    "build_warning_report",
    "score_legacy_segment_warnings",
    "reconcile_warning_reports",
]
