"""Parallel multi-norm monitor (sections 73-77).

Each compiled norm gets its own independent :class:`SingleNormMonitor`;
the same :class:`MonitorInputStep` is forwarded to all of them and every
norm resolves only the predicates/events it needs. No combined automaton
is built. The overall verdict is the frozen reduction
(VIOLATION > UNKNOWN > SAFE) while all per-norm results -- including
NO_ACTIVATION labels and every violation record -- are preserved.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from .ctoa import CTOAEngine
from .debug import publish_debug
from .exceptions import CTOAError
from .monitor import SingleNormMonitor, trace_digest
from .predicates import PredicateResolverRegistry
from .protocol import TransitionGuardRegistry
from .types import (
    CompiledCTOA,
    MonitorInputStep,
    MonitorStepResult,
    MultiNormRunResult,
    NormRunResult,
    ViolationRecord,
    aggregate_verdicts,
)


class MultiNormMonitor:
    """Run several compiled norms side by side over one step stream."""

    def __init__(self, compiled_norms: Sequence[CompiledCTOA], *,
                 guards: Optional[TransitionGuardRegistry] = None,
                 registry: Optional[PredicateResolverRegistry] = None) -> None:
        norms = tuple(compiled_norms)
        seen: Dict[str, CompiledCTOA] = {}
        for compiled in norms:
            if compiled.norm_id in seen:
                raise CTOAError(
                    f"duplicate norm_id in MultiNormMonitor: {compiled.norm_id!r}")
            seen[compiled.norm_id] = compiled
        self._compiled = norms
        self._monitors = tuple(
            SingleNormMonitor(compiled, guards=guards, registry=registry)
            for compiled in norms)
        self._result: Optional[MultiNormRunResult] = None

    @property
    def norm_ids(self) -> Tuple[str, ...]:
        return tuple(compiled.norm_id for compiled in self._compiled)

    @property
    def monitors(self) -> Tuple[SingleNormMonitor, ...]:
        return self._monitors

    def monitor_for(self, norm_id: str) -> SingleNormMonitor:
        for monitor in self._monitors:
            if monitor.compiled.norm_id == norm_id:
                return monitor
        raise CTOAError(f"unknown norm_id: {norm_id!r}")

    def reset(self) -> None:
        for monitor in self._monitors:
            monitor.reset()
        self._result = None

    def step(self, step: MonitorInputStep) -> Tuple[MonitorStepResult, ...]:
        """Prepare all norms before committing any; reject the whole step."""
        prepared = [monitor._engine.prepare(step) for monitor in self._monitors]
        for monitor, (candidate, result, diagnostics) in zip(self._monitors, prepared):
            monitor._engine.commit(candidate)
            monitor._result = None
        self._result = None
        for _, _, diagnostics in prepared:
            publish_debug(diagnostics)
        return tuple(result for _, result, _ in prepared)

    def finalize(self, *, trace_complete: bool = True,
                 trace_hash: Optional[str] = None) -> MultiNormRunResult:
        results: Tuple[NormRunResult, ...] = tuple(
            monitor.finalize(trace_complete=trace_complete,
                             trace_hash=trace_hash)
            for monitor in self._monitors)
        verdicts = {result.norm_id: result.verdict for result in results}
        aggregate = aggregate_verdicts(result.verdict for result in results)
        self._result = MultiNormRunResult(
            aggregate_verdict=aggregate,
            results=results,
            verdicts_by_norm=verdicts)
        return self._result

    def result(self) -> MultiNormRunResult:
        if self._result is None:
            raise CTOAError("finalize() must be called before result()")
        return self._result

    def violation_records(self) -> Tuple[ViolationRecord, ...]:
        """All violation records across norms, in norm order."""
        records = []
        for monitor in self._monitors:
            records.extend(monitor.violation_records())
        return tuple(records)


def evaluate_multi_trace(compiled_norms: Sequence[CompiledCTOA],
                         trace: Sequence[MonitorInputStep], *,
                         guards: Optional[TransitionGuardRegistry] = None,
                         registry: Optional[PredicateResolverRegistry] = None,
                         trace_complete: bool = True) -> MultiNormRunResult:
    """Offline evaluation of several norms over one ordered trace."""
    monitor = MultiNormMonitor(compiled_norms, guards=guards, registry=registry)
    steps = tuple(trace)
    for step in steps:
        monitor.step(step)
    return monitor.finalize(trace_complete=trace_complete,
                            trace_hash=trace_digest(steps))
