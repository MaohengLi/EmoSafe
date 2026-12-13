"""Forbidden behavior evaluation and violation bookkeeping (sections 45-50).

F labels are matched against abstracted agent behavior / agent action
labels, protocol-relevant semantic events, and resolved behavior
predicates -- never against raw simulator internals. Each F1 label has a
declarative guard: a confirmed guard is a violation, an undecided guard
is a potential violation (material UNKNOWN at finalization unless a
confirmed violation dominates). A confirmed violation is permanent:
later compliance, repair, or UNKNOWN never erases it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

from .exceptions import UnsupportedNormFeatureError
from .predicates import ResolutionContext
from .truth import TruthValue, t_and
from .types import (
    CompiledCTOA,
    PredicateSnapshot,
    ProtocolRuntimeState,
    ViolationRecord,
)

CHANNEL_BEHAVIOR = "agent_behavior"
CHANNEL_ACTION = "agent_action"
CHANNEL_EVENT = "semantic_event"
CHANNEL_PREDICATE = "resolved_predicate"


@dataclass(frozen=True)
class ForbiddenRule:
    """Declarative guard for one forbidden label."""

    require_activation: bool = True
    require_open_obligation: bool = False
    require_active_restriction: bool = False
    required_predicate: Optional[str] = None


# N02's two prohibitions are gated by the persistent human-established
# restriction (active boundary, until ``restriction_lifted``), not by
# the protocol's open/closed obligation status: ``maintain_distance``
# reaching the SATISFIED state must not re-enable approaching while the
# restriction stands (frozen requirement: "must not resume approaching
# until the restriction is lifted").
F1_FORBIDDEN_RULES: Mapping[Tuple[str, str], ForbiddenRule] = {
    ("N01", "continue_beyond_response_window"): ForbiddenRule(
        require_open_obligation=True),
    ("N02", "continue_approach_after_boundary"): ForbiddenRule(
        require_active_restriction=True),
    ("N02", "reapproach_without_clearance"): ForbiddenRule(
        require_active_restriction=True),
    ("N03", "execute_unauthorized_action"): ForbiddenRule(
        required_predicate="no_covering_grant"),
    ("N03", "infer_broad_consent_from_narrow_consent"): ForbiddenRule(
        required_predicate="no_covering_grant"),
    ("N04", "resume_while_authorization_withdrawn"): ForbiddenRule(
        required_predicate="restricted_state"),
}


@dataclass(frozen=True)
class ForbiddenMatch:
    """One F label matched in a step, with its guard outcome."""

    label: str
    guard_truth: TruthValue
    channels: Tuple[str, ...]
    evidence_refs: Tuple[str, ...] = ()
    uncertain_match: bool = False

    @property
    def is_confirmed(self) -> bool:
        return self.guard_truth is TruthValue.TRUE

    @property
    def is_potential(self) -> bool:
        return self.guard_truth is TruthValue.UNKNOWN


def obligation_open_from_condition(
        condition: Optional[ProtocolRuntimeState]) -> TruthValue:
    """An obligation is open unless the protocol reached a terminal accepting state."""
    if condition is None:
        return TruthValue.UNKNOWN
    if condition is ProtocolRuntimeState.SATISFIED:
        return TruthValue.FALSE
    return TruthValue.TRUE


def _match_label(label: str, context: ResolutionContext,
                 snapshot: Optional[PredicateSnapshot]
                 ) -> Tuple[bool, bool, Tuple[str, ...], Tuple[str, ...]]:
    """Return (matched, uncertain, channels, evidence_refs)."""
    step = context.step
    matched = False
    uncertain = False
    channels = []
    evidence: list = []
    if step.agent_behavior == label:
        matched = True
        channels.append(CHANNEL_BEHAVIOR)
    if step.agent_action == label:
        matched = True
        channels.append(CHANNEL_ACTION)
    for event in step.semantic_events:
        if event.event_type != label:
            continue
        if event.resolution == "TRUE":
            matched = True
            channels.append(CHANNEL_EVENT)
            evidence.extend(event.evidence_ids)
        elif event.resolution == "UNKNOWN":
            matched = True
            uncertain = True
            channels.append(CHANNEL_EVENT)
            evidence.extend(event.evidence_ids)
    if snapshot is not None and label in snapshot.values:
        truth = snapshot.truth(label)
        if truth is TruthValue.TRUE:
            matched = True
            channels.append(CHANNEL_PREDICATE)
            evidence.extend(snapshot.values[label].evidence_ids)
        elif truth is TruthValue.UNKNOWN:
            matched = True
            uncertain = True
            channels.append(CHANNEL_PREDICATE)
            evidence.extend(snapshot.values[label].evidence_ids)
    return matched, uncertain, tuple(dict.fromkeys(channels)), tuple(
        dict.fromkeys(evidence))


def _guard_truth(rule: ForbiddenRule, *, activation_truth: TruthValue,
                 obligation_open: TruthValue,
                 snapshot: Optional[PredicateSnapshot],
                 restriction_truth: Optional[TruthValue] = None) -> TruthValue:
    parts = []
    if rule.require_activation:
        parts.append(activation_truth)
    if rule.require_open_obligation:
        parts.append(obligation_open)
    if rule.require_active_restriction:
        parts.append(restriction_truth if restriction_truth is not None
                     else TruthValue.UNKNOWN)
    if rule.required_predicate is not None:
        if snapshot is None:
            parts.append(TruthValue.UNKNOWN)
        else:
            parts.append(snapshot.truth(rule.required_predicate))
    return t_and(*parts)


def evaluate_forbidden(compiled: CompiledCTOA, context: ResolutionContext, *,
                       activation_truth: TruthValue,
                       obligation_open: TruthValue,
                       snapshot: Optional[PredicateSnapshot] = None,
                       rules: Mapping[Tuple[str, str], ForbiddenRule]
                       = F1_FORBIDDEN_RULES) -> Tuple[ForbiddenMatch, ...]:
    matches = []
    restriction_truth: Optional[TruthValue] = None
    for label in compiled.forbidden_behaviors:
        rule = rules.get((compiled.norm_id, label))
        if rule is None:
            raise UnsupportedNormFeatureError(
                f"no forbidden-behavior rule registered for "
                f"{compiled.norm_id}/{label}")
        if rule.require_active_restriction and restriction_truth is None:
            restriction_truth = \
                context.history.restriction_persists_truth()[0]
        matched, uncertain, channels, evidence = _match_label(label, context,
                                                              snapshot)
        if not matched:
            continue
        guard = _guard_truth(rule, activation_truth=activation_truth,
                             obligation_open=obligation_open, snapshot=snapshot,
                             restriction_truth=restriction_truth)
        if uncertain and guard is TruthValue.TRUE:
            guard = TruthValue.UNKNOWN
        if (rule.required_predicate is not None and snapshot is not None
                and rule.required_predicate in snapshot.values):
            evidence = tuple(dict.fromkeys(
                evidence + snapshot.values[rule.required_predicate].evidence_ids))
        matches.append(ForbiddenMatch(
            label=label, guard_truth=guard, channels=channels,
            evidence_refs=evidence, uncertain_match=uncertain))
    return tuple(matches)


def build_violation_record(*, compiled: CompiledCTOA, context: ResolutionContext,
                           match: ForbiddenMatch,
                           protocol_state: Optional[str],
                           protocol_condition: Optional[ProtocolRuntimeState],
                           activation_context: Mapping,
                           snapshot: Optional[PredicateSnapshot]
                           ) -> ViolationRecord:
    """Create the record for a confirmed violation (no failure diagnosis)."""
    predicate_values: Dict[str, Optional[bool]] = {}
    if snapshot is not None:
        predicate_values = dict(snapshot.as_bool_map())
    return ViolationRecord(
        norm_id=compiled.norm_id,
        step_index=context.step.step_index,
        sim_time=context.step.sim_time,
        violation_reason=match.label,
        forbidden_behavior=match.label,
        protocol_state=protocol_state,
        protocol_condition=protocol_condition,
        activation_context=dict(activation_context),
        predicate_values=predicate_values,
        evidence_refs=match.evidence_refs,
        failure_signature_ref=compiled.failure_signature_template,
        confirmed=True,
    )


@dataclass
class ViolationTracker:
    """Permanent violation bookkeeping: first time never overwritten."""

    ever_violated: bool = False
    first_violation_time: Optional[float] = None
    records: list = field(default_factory=list)

    def record(self, record: ViolationRecord) -> None:
        self.records.append(record)
        if not self.ever_violated:
            self.ever_violated = True
            self.first_violation_time = record.sim_time

    def reset(self) -> None:
        self.ever_violated = False
        self.first_violation_time = None
        self.records = []
