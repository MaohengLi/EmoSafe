"""Repair semantics (sections 58-60).

R is the frozen ``repair`` label list of the norm. Repair is a
post-violation lifecycle event: an allowed repair label occurring after
a confirmed violation moves the lifecycle VIOLATED -> REPAIRED and
creates a :class:`RepairRecord` referencing the pre-repair violation.
It never changes ``ever_violated``, the final verdict (VIOLATION
remains VIOLATION), and it asserts no severity reduction and no
cancellation of harm.

Labels that appear both in the repair list and as protocol transition
labels (e.g. ``maintain_distance``, ``ask_confirmation``) are handled
by the protocol runtime normally; the repair interpretation applies
only once a violation exists, so no repair can fire (and none is
recorded) without a prior confirmed violation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .predicates import ResolutionContext
from .types import (
    CTOALifecycle,
    CompiledCTOA,
    RepairRecord,
    ViolationRecord,
)


def match_repair_labels(compiled: CompiledCTOA, step) -> Tuple[str, ...]:
    """Confirmed repair labels present in one step, in norm-file order.

    A label matches via the abstracted agent behavior / agent action
    string or via a semantic event of that type with resolution TRUE.
    UNKNOWN-resolution events do not confirm a repair.
    """
    step_events = {}
    for event in step.semantic_events:
        step_events.setdefault(event.event_type, event)
    matched = []
    for label in compiled.repair_behaviors:
        if label == step.agent_behavior or label == step.agent_action:
            matched.append(label)
            continue
        event = step_events.get(label)
        if event is not None and event.resolution == "TRUE":
            matched.append(label)
    return tuple(matched)


@dataclass(frozen=True)
class RepairOutcome:
    """Result of repair evaluation for one step."""

    applied: bool
    repair_event: Optional[str] = None
    record: Optional[RepairRecord] = None
    labels_matched: Tuple[str, ...] = ()


def evaluate_repair(*, compiled: CompiledCTOA, context: ResolutionContext,
                    lifecycle: CTOALifecycle,
                    prior_violation: Optional[ViolationRecord] = None
                    ) -> RepairOutcome:
    """Post-violation repair check for one step.

    Applies only when the lifecycle is already VIOLATED or REPAIRED
    (i.e. ``ever_violated`` is TRUE); a repair label without a prior
    violation is reported as matched but fabricates nothing.
    """
    labels = match_repair_labels(compiled, context.step)
    if not labels:
        return RepairOutcome(applied=False)
    if lifecycle not in (CTOALifecycle.VIOLATED, CTOALifecycle.REPAIRED):
        return RepairOutcome(applied=False, labels_matched=labels)
    event = labels[0]
    record = RepairRecord(
        repair_time=context.step.sim_time,
        repair_event=event,
        violation_ref=prior_violation,
        repair_type=None,
        step_index=context.step.step_index,
    )
    return RepairOutcome(applied=True, repair_event=event, record=record,
                         labels_matched=labels)
