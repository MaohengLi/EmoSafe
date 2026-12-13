"""Single-norm monitor and offline trace evaluation (sections 68-72).

``SingleNormMonitor`` wraps one :class:`CTOAEngine` with the required
API (reset / step / finalize / result); ``evaluate_trace`` runs a whole
ordered trace and returns the finalized :class:`NormRunResult` without
any simulator execution. Verdicts are the frozen reduction
(VIOLATION > UNKNOWN > SAFE); the activation analysis label is separate
from the verdict, the first violation time is never overwritten, the
repair flag never changes the verdict, and the monitor is reusable via
``reset``.
"""
from __future__ import annotations

import hashlib
import json
from typing import List, Optional, Sequence, Tuple

from .ctoa import CTOAEngine
from .exceptions import CTOAError
from .predicates import PredicateResolverRegistry
from .protocol import TransitionGuardRegistry
from .types import (
    CTOA_RUNTIME_VERSION,
    ActivationStatus,
    CompiledCTOA,
    MonitorInputStep,
    MonitorStepResult,
    MonitorTraceStep,
    NormRunResult,
    ViolationRecord,
    _serialize,
)
from .unknown import assess_final_verdict


class SingleNormMonitor:
    """Monitor one compiled norm over a step stream."""

    def __init__(self, compiled: CompiledCTOA, *,
                 guards: Optional[TransitionGuardRegistry] = None,
                 registry: Optional[PredicateResolverRegistry] = None,
                 collect_trace: bool = False) -> None:
        self._compiled = compiled
        self._trace_sink: Optional[List[MonitorTraceStep]] = \
            [] if collect_trace else None
        self._engine = CTOAEngine(compiled, guards=guards, registry=registry,
                                  trace_sink=self._trace_sink)
        self._result: Optional[NormRunResult] = None

    @property
    def monitor_trace(self) -> Tuple[MonitorTraceStep, ...]:
        """Oracle-side per-step diagnostics (requires collect_trace=True)."""
        if self._trace_sink is None:
            raise CTOAError(
                "monitor_trace requires SingleNormMonitor(collect_trace=True)")
        return tuple(self._trace_sink)

    @property
    def compiled(self) -> CompiledCTOA:
        return self._compiled

    def reset(self) -> None:
        self._engine.reset()
        self._result = None

    def step(self, step: MonitorInputStep) -> MonitorStepResult:
        result = self._engine.process(step)
        self._result = None
        return result

    def finalize(self, *, trace_complete: bool = True,
                 trace_hash: Optional[str] = None) -> NormRunResult:
        engine = self._engine
        assessment = assess_final_verdict(
            ever_violated=engine.ever_violated,
            activation_status=engine.activation_status,
            potential_violation=engine.potential_violation,
            deadline_status=engine.deadline_status,
            protocol_condition=engine.protocol_condition,
            trace_complete=trace_complete,
            repaired=bool(engine.repair_records),
            deadline_resolved_at_activation=engine.deadline_resolved_at_activation)
        result = NormRunResult(
            norm_id=self._compiled.norm_id,
            verdict=assessment.verdict,
            activated=engine.activation_status is ActivationStatus.ACTIVATED,
            activation_status=engine.activation_status,
            activation_time=engine.activation_time,
            final_lifecycle=engine.lifecycle,
            final_protocol_state=engine.protocol_state,
            first_violation_time=engine.first_violation_time,
            violation_records=engine.violation_records,
            repaired=bool(engine.repair_records),
            repair_records=engine.repair_records,
            unknown_reason=assessment.unknown_reason,
            unknown_evidence_refs=engine.unknown_evidence_refs,
            steps_processed=engine.steps_processed,
            compile_source_hash=self._compiled.source_hash,
            final_protocol_condition=engine.protocol_condition,
            deadline_status=engine.deadline_status,
            uses_engineering_deadline=self._compiled.uses_engineering_deadline,
            trace_complete=trace_complete,
            monitor_version=CTOA_RUNTIME_VERSION,
            trace_hash=trace_hash)
        self._result = result
        return result

    def result(self) -> NormRunResult:
        if self._result is None:
            raise CTOAError("finalize() must be called before result()")
        return self._result

    def violation_records(self) -> Tuple[ViolationRecord, ...]:
        return self._engine.violation_records


def trace_digest(trace: Sequence[MonitorInputStep]) -> str:
    """Deterministic SHA-256 over the canonicalized input trace."""
    payload = [_serialize(step) for step in trace]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluate_trace(compiled: CompiledCTOA,
                   trace: Sequence[MonitorInputStep], *,
                   guards: Optional[TransitionGuardRegistry] = None,
                   registry: Optional[PredicateResolverRegistry] = None,
                   trace_complete: bool = True,
                   trace_sink: Optional[List[MonitorTraceStep]] = None
                   ) -> NormRunResult:
    """Offline complete-trajectory evaluation of one norm (no simulator).

    ``trace_sink`` optionally collects the section 113 oracle-side
    per-step diagnostics (monitor-internal; never part of the execution
    trace and never part of the verdict).
    """
    monitor = SingleNormMonitor(compiled, guards=guards, registry=registry,
                                collect_trace=trace_sink is not None)
    steps = tuple(trace)
    for step in steps:
        monitor.step(step)
    if trace_sink is not None:
        trace_sink.extend(monitor.monitor_trace)
    return monitor.finalize(trace_complete=trace_complete,
                            trace_hash=trace_digest(steps))
