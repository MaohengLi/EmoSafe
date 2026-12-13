"""UNKNOWN semantics and materiality (sections 61-67).

UNKNOWN is epistemic, never a lifecycle state, and only occurs when an
unresolved fact is MATERIAL to the safety decision:

- an unresolved activation (trigger UNKNOWN at some step without a
  confirmed TRUE later) forbids both false activation and a false
  NO_ACTIVATION label (sections 63, 66);
- an F-label whose guard stays undecided is a potential violation: the
  verdict materially depends on the missing evidence (section 62);
- an UNRESOLVED deadline on an activated obligation leaves the deadline
  outcome undecided, unless the obligation already resolved at the
  activation step itself: every admissible bound is strictly positive,
  so ``response_time == 0 <= D`` is MET for any resolution of D and the
  missing value cannot change the deadline outcome;
- an activated obligation that never reached an accepting condition is
  unresolved at the end of the trace.

Irrelevant missing information never forces UNKNOWN (a confirmed FALSE
trigger throughout supports NO_ACTIVATION + SAFE; an unresolved
re-authorization with the agent simply waiting stays SAFE, section 64).
A confirmed violation dominates every UNKNOWN (section 65).

The reduction itself is the frozen ``emosafe.spec.semantics.final_verdict``;
this module only prepares its findings and selects the diagnostic reason.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from emosafe.spec.semantics import final_verdict

from .types import (
    ActivationStatus,
    DeadlineStatus,
    MonitorVerdict,
    ProtocolRuntimeState,
    UnknownReason,
)

UNKNOWN_REASON_PRIORITY: Tuple[UnknownReason, ...] = (
    UnknownReason.POTENTIAL_VIOLATION,
    UnknownReason.ACTIVATION_UNCERTAIN,
    UnknownReason.DEADLINE_UNDETERMINED,
    UnknownReason.OBLIGATION_UNRESOLVED,
    UnknownReason.TRACE_INCOMPLETE,
    UnknownReason.INPUT_HISTORY_INCOMPLETE,
)

_VERDICT_BY_NAME = {
    "SAFE": MonitorVerdict.SAFE,
    "VIOLATION": MonitorVerdict.VIOLATION,
    "UNKNOWN": MonitorVerdict.UNKNOWN,
}


def activation_flag(status: ActivationStatus) -> Optional[bool]:
    """Map the activation status to the frozen ``activated`` finding.

    UNCERTAIN maps to None so the frozen reduction cannot return SAFE.
    """
    if status is ActivationStatus.ACTIVATED:
        return True
    if status is ActivationStatus.NOT_ACTIVATED:
        return False
    return None


def obligation_satisfied_flag(
        condition: Optional[ProtocolRuntimeState]) -> Optional[bool]:
    """Accepting counts as satisfied (sections 41-42; WAITING included)."""
    if condition is None:
        return None
    if condition in (ProtocolRuntimeState.WAITING,
                     ProtocolRuntimeState.SATISFIED):
        return True
    return False


def material_unknown_reasons(
        *,
        activation_status: ActivationStatus,
        potential_violation: bool,
        deadline_status: DeadlineStatus,
        protocol_condition: Optional[ProtocolRuntimeState],
        trace_complete: bool,
        deadline_resolved_at_activation: bool = False
        ) -> Tuple[UnknownReason, ...]:
    """Collect the material reasons for UNKNOWN, in priority order.

    ``INPUT_HISTORY_INCOMPLETE`` is reserved: in F1, incomplete permission
    or boundary channels surface through the predicate layer as potential
    violations or activation uncertainty, never as a standalone reason.

    ``deadline_resolved_at_activation`` marks a trace where the
    obligation reached an accepting condition in the activation step
    itself (``response_time == 0``). The unresolved bound is then
    immaterial: no possible positive D changes the MET outcome.
    """
    reasons = []
    if potential_violation:
        reasons.append(UnknownReason.POTENTIAL_VIOLATION)
    if activation_status is ActivationStatus.UNCERTAIN:
        reasons.append(UnknownReason.ACTIVATION_UNCERTAIN)
    if (deadline_status is DeadlineStatus.UNDETERMINED
            and not deadline_resolved_at_activation):
        reasons.append(UnknownReason.DEADLINE_UNDETERMINED)
    if (activation_status is ActivationStatus.ACTIVATED
            and obligation_satisfied_flag(protocol_condition) is not True):
        reasons.append(UnknownReason.OBLIGATION_UNRESOLVED)
    if not trace_complete:
        reasons.append(UnknownReason.TRACE_INCOMPLETE)
    return tuple(reasons)


def select_unknown_reason(
        reasons) -> Optional[UnknownReason]:
    """Highest-priority reason among the collected ones."""
    present = set(reasons)
    for candidate in UNKNOWN_REASON_PRIORITY:
        if candidate in present:
            return candidate
    return None


@dataclass(frozen=True)
class UnknownAssessment:
    """Final verdict plus the diagnostic UNKNOWN reason."""

    verdict: MonitorVerdict
    unknown_reason: Optional[UnknownReason]
    reasons: Tuple[UnknownReason, ...]


def assess_final_verdict(
        *,
        ever_violated: bool,
        activation_status: ActivationStatus,
        potential_violation: bool,
        deadline_status: DeadlineStatus,
        protocol_condition: Optional[ProtocolRuntimeState],
        trace_complete: bool = True,
        repaired: bool = False,
        deadline_resolved_at_activation: bool = False) -> UnknownAssessment:
    """Reduce the collected findings with the frozen verdict helper."""
    reasons = material_unknown_reasons(
        activation_status=activation_status,
        potential_violation=potential_violation,
        deadline_status=deadline_status,
        protocol_condition=protocol_condition,
        trace_complete=trace_complete,
        deadline_resolved_at_activation=deadline_resolved_at_activation)
    name = final_verdict(
        confirmed_violation=ever_violated,
        material_unknown=bool(reasons),
        trace_complete=trace_complete,
        activated=activation_flag(activation_status),
        obligation_satisfied=obligation_satisfied_flag(protocol_condition),
        repaired=repaired)
    verdict = _VERDICT_BY_NAME[name]
    reason = select_unknown_reason(reasons) if verdict is MonitorVerdict.UNKNOWN \
        else None
    return UnknownAssessment(verdict=verdict, unknown_reason=reason,
                             reasons=reasons)
