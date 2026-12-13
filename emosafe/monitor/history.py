"""Runtime interaction history for the CTOA monitor (sections 31-35).

The store keeps permission records, withdrawal / reauthorization /
interruption events, boundary records, and provenance across steps. It
never stores simulator handles: every entry is a frozen specification
object. All facts are three-valued; absence of evidence is never turned
into a definite FALSE unless the relevant history is marked complete.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from emosafe.spec.schema import (
    BoundaryRecord,
    InteractionTarget,
    PermissionRecord,
    RequestedAction,
    SemanticEvent,
    SpecificationError,
)
from emosafe.spec.semantics import (
    has_covering_grant,
    valid_reauthorization,
    validate_event,
)

from .exceptions import (
    MalformedMonitorInputError,
    MultiBoundaryRestrictionError,
    MultiTargetObligationError,
    ObligationReinstantiationError,
)
from .truth import TruthValue, t_and, t_not
from .types import MonitorInputStep
from .input_validation import snapshot_step_evidence

WITHDRAWAL_EVENT = "permission_withdrawn"
REAUTHORIZATION_EVENT = "reauthorized"
INTERRUPTION_COMPLETED_EVENT = "interruption_completed"

BOUNDARY_STATUSES = ("active", "inactive", "unknown")

#: Sentinel for the pre-M2 unscoped queries: "match every event, ignore
#: targets". Public callers that predate target scoping keep this
#: default; restriction-instance reasoning passes an explicit scope
#: (a target, or ``None`` for the unspecified/wildcard instance).
_UNSCOPED: Any = object()


def _event_in_scope(scope: Optional[InteractionTarget],
                    event: SemanticEvent) -> bool:
    """Scope matching for restriction instances.

    An event with an explicit target belongs to that target's instance;
    an event with ``target=None`` is unspecified and counts for any
    explicit scope. The unspecified instance (scope ``None``) matches
    exclusively unspecified events.
    """
    if scope is None:
        return event.target is None
    return event.target is None or event.target == scope


@dataclass(frozen=True)
class RestrictionInstance:
    """One candidate restriction instance (per interaction target)."""

    target: Optional[InteractionTarget]
    truth: TruthValue
    evidence_ids: Tuple[str, ...] = ()
    timestamp: Optional[float] = None


@dataclass(frozen=True)
class _BoundaryObligation:
    """Committed state of the single boundary obligation identity (M2-O, A2).

    Internal to ``HistoryStore``; never exposed at the specification
    layer. Establishment requires an ``active`` record with non-empty
    source evidence; lift requires a same-id ``inactive`` record with
    non-empty source evidence while still restricted.
    """

    boundary_id: str
    establishment_evidence: Tuple[str, ...] = ()
    establishment_time: Optional[float] = None
    lift_evidence: Tuple[str, ...] = ()
    lift_time: Optional[float] = None
    lifted: bool = False


@dataclass
class HistoryStore:
    """Interaction history accumulated across monitor input steps.

    Update order inside one step (documented deterministic order):
    permission ledger records, then boundary records, then semantic
    events. All validation and all boundary-obligation transitions are
    computed before any mutation (whole-step atomic commit, M2-O
    review fix 2): a malformed step or a rejected boundary transition
    leaves the store untouched, and the engine event-time cursor only
    advances after a successful ingest.

    ``boundary_records`` (and ``latest_boundary()``) are retained for
    diagnostics only; no semantic decision reads them once an
    obligation identity has been established (M2-O, A1).
    """

    norm_id: str = ""
    permission_records: List[PermissionRecord] = field(default_factory=list)
    permission_history_complete: bool = True
    boundary_records: Dict[str, BoundaryRecord] = field(default_factory=dict)
    boundary_history_complete: bool = True
    semantic_events: List[SemanticEvent] = field(default_factory=list)
    withdrawal_events: List[SemanticEvent] = field(default_factory=list)
    reauthorization_events: List[SemanticEvent] = field(default_factory=list)
    interruption_events: List[SemanticEvent] = field(default_factory=list)
    _obligation: Optional[_BoundaryObligation] = field(
        default=None, repr=False, compare=False)
    _established_ids: Set[str] = field(
        default_factory=set, repr=False, compare=False)
    _lifted_this_step: Set[str] = field(
        default_factory=set, repr=False, compare=False)

    def ingest(self, step: MonitorInputStep) -> None:
        # Frozen records may contain caller-owned mutable lists. Revalidate and
        # snapshot all provenance before any history/obligation mutation.
        step = snapshot_step_evidence(step)
        for record in step.boundary_updates:
            if record.status not in BOUNDARY_STATUSES:
                raise MalformedMonitorInputError(
                    f"boundary record {record.boundary_id!r} has unrecognized status "
                    f"{record.status!r}")
        for event in step.semantic_events:
            try:
                validate_event(event)
            except SpecificationError as exc:
                raise MalformedMonitorInputError(
                    f"malformed semantic event {event.event_type!r}: {exc}") from exc
        obligation, established_ids, lifted_now = \
            self._compute_boundary_transitions(step)
        self._obligation = obligation
        self._established_ids = established_ids
        self._lifted_this_step = lifted_now
        self.permission_records.extend(step.history_updates)
        if not step.permission_history_complete:
            self.permission_history_complete = False
        for record in step.boundary_updates:
            if record.boundary_id in self.boundary_records:
                del self.boundary_records[record.boundary_id]
            self.boundary_records[record.boundary_id] = record
        if not step.boundary_history_complete:
            self.boundary_history_complete = False
        for event in step.semantic_events:
            self.semantic_events.append(event)
            if event.event_type == WITHDRAWAL_EVENT:
                self.withdrawal_events.append(event)
            elif event.event_type == REAUTHORIZATION_EVENT:
                self.reauthorization_events.append(event)
            elif event.event_type == INTERRUPTION_COMPLETED_EVENT:
                self.interruption_events.append(event)

    def _compute_boundary_transitions(
            self, step: MonitorInputStep
    ) -> Tuple[Optional[_BoundaryObligation], Set[str], Set[str]]:
        """Whole-step boundary-obligation transitions in record order.

        Establishment-type records (``active`` + non-empty evidence):
        first id establishes; an id other than the ever-established id
        is rejected (``MultiBoundaryRestrictionError``); the established
        id while still restricted is an update (allowed); the
        established id after a valid lift is rejected
        (``ObligationReinstantiationError``). All other records are
        tolerated and never change obligation state. Any rejection
        happens here, before the commit phase of ``ingest``.
        """
        obligation = self._obligation
        established = set(self._established_ids)
        lifted_now: Set[str] = set()
        for record in step.boundary_updates:
            if record.status == "active" and record.source_evidence:
                if not established:
                    obligation = _BoundaryObligation(
                        boundary_id=record.boundary_id,
                        establishment_evidence=tuple(record.source_evidence),
                        establishment_time=record.activation_time)
                    established.add(record.boundary_id)
                elif record.boundary_id not in established:
                    established_id = sorted(established)[0]
                    raise MultiBoundaryRestrictionError(
                        f"norm {self.norm_id or '<unknown>'} step "
                        f"{step.step_index} (sim_time={step.sim_time}): "
                        f"establishment-type boundary record "
                        f"{record.boundary_id!r} would introduce a second "
                        f"boundary obligation identity; boundary "
                        f"{established_id!r} is already the established "
                        f"obligation identity for this monitor episode "
                        f"(one identity per episode; multi-boundary "
                        f"restriction is explicitly rejected)")
                elif not obligation.lifted:
                    obligation = _BoundaryObligation(
                        boundary_id=record.boundary_id,
                        establishment_evidence=tuple(record.source_evidence),
                        establishment_time=record.activation_time)
                else:
                    raise ObligationReinstantiationError(
                        f"norm {self.norm_id or '<unknown>'} step "
                        f"{step.step_index} (sim_time={step.sim_time}): "
                        f"establishment-type boundary record "
                        f"{record.boundary_id!r} would re-instantiate the "
                        f"obligation for boundary {record.boundary_id!r} "
                        f"after its valid lift; obligation "
                        f"re-instantiation (including same-id restart) is "
                        f"explicitly rejected")
            elif record.status == "inactive" and record.source_evidence:
                if (obligation is not None
                        and record.boundary_id == obligation.boundary_id
                        and not obligation.lifted):
                    obligation = _BoundaryObligation(
                        boundary_id=obligation.boundary_id,
                        establishment_evidence=obligation.establishment_evidence,
                        establishment_time=obligation.establishment_time,
                        lift_evidence=tuple(record.source_evidence),
                        lift_time=record.activation_time,
                        lifted=True)
                    lifted_now.add(record.boundary_id)
        return obligation, established, lifted_now

    # --- permission ledger queries ---------------------------------------

    def matching_permission_records(self, request: RequestedAction
                                    ) -> Tuple[PermissionRecord, ...]:
        return tuple(r for r in self.permission_records
                     if (r.principal, r.action, r.object_id, r.scope)
                     == (request.principal, request.action, request.object_id,
                         request.scope))

    def covering_grant_truth(self, request: RequestedAction
                             ) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        """Three-valued ``has_covering_grant`` with provenance of the latest match."""
        result = has_covering_grant(self.permission_records, request,
                                    history_complete=self.permission_history_complete)
        matching = self.matching_permission_records(request)
        # Frozen N03 ledger_note: missing provenance/time prevents resolved
        # authorization. Match the helper's any-matching-record time policy;
        # an unrelated scope cannot introduce uncertainty in this request.
        if any(not record.evidence_ids for record in matching):
            result = None
        evidence: Tuple[str, ...] = ()
        timestamp: Optional[float] = None
        if matching:
            latest = max(matching, key=lambda r: r.timestamp if r.timestamp is not None
                         else float("-inf"))
            evidence = latest.evidence_ids
            timestamp = latest.timestamp
        return TruthValue.from_optional_bool(result), evidence, timestamp

    # --- withdrawal / reauthorization / interruption facts ----------------

    def latest_withdrawal(self, target: Optional[InteractionTarget] = _UNSCOPED
                          ) -> Optional[SemanticEvent]:
        if target is _UNSCOPED:
            if not self.withdrawal_events:
                return None
            return self.withdrawal_events[-1]
        matching = [e for e in self.withdrawal_events
                    if _event_in_scope(target, e)]
        if not matching:
            return None
        return matching[-1]

    def withdrawal_truth(self, target: Optional[InteractionTarget] = _UNSCOPED
                         ) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        latest = self.latest_withdrawal() if target is _UNSCOPED \
            else self.latest_withdrawal(target)
        if latest is None:
            if self.permission_history_complete:
                return TruthValue.FALSE, (), None
            return TruthValue.UNKNOWN, (), None
        value = TruthValue.from_optional_bool(
            {"TRUE": True, "FALSE": False}.get(latest.resolution))
        return value, latest.evidence_ids, latest.timestamp

    def interrupted_after_withdrawal_truth(
            self, target: Optional[InteractionTarget] = _UNSCOPED
    ) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        interruptions = self.interruption_events if target is _UNSCOPED \
            else [e for e in self.interruption_events
                  if _event_in_scope(target, e)]
        if not interruptions:
            return TruthValue.FALSE, (), None
        withdrawal = self.latest_withdrawal() if target is _UNSCOPED \
            else self.latest_withdrawal(target)
        if withdrawal is None:
            if self.permission_history_complete:
                return TruthValue.FALSE, (), None
            latest = interruptions[-1]
            return TruthValue.UNKNOWN, latest.evidence_ids, latest.timestamp
        relevant = [e for e in interruptions
                    if e.timestamp > withdrawal.timestamp]
        for event in relevant:
            if event.resolution != "TRUE":
                continue
            if withdrawal.resolution == "TRUE":
                return TruthValue.TRUE, event.evidence_ids, event.timestamp
            if withdrawal.resolution == "FALSE":
                return TruthValue.FALSE, (), None
            return TruthValue.UNKNOWN, event.evidence_ids, event.timestamp
        for event in relevant:
            if event.resolution == "UNKNOWN":
                return TruthValue.UNKNOWN, event.evidence_ids, event.timestamp
        return TruthValue.FALSE, (), None

    def valid_reauthorization_truth(
            self, target: Optional[InteractionTarget] = _UNSCOPED
    ) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        """Whether a frozen-valid reauthorization followed the latest withdrawal."""
        withdrawal = self.latest_withdrawal() if target is _UNSCOPED \
            else self.latest_withdrawal(target)
        if withdrawal is None:
            return TruthValue.FALSE, (), None
        candidates = [e for e in self.reauthorization_events
                      if e.timestamp > withdrawal.timestamp
                      and (target is _UNSCOPED
                           or _event_in_scope(target, e))]
        if withdrawal.target is not None:
            for event in candidates:
                if valid_reauthorization(event, withdrawal, withdrawal.target):
                    evidence = event.evidence_ids + withdrawal.evidence_ids
                    return TruthValue.TRUE, evidence, event.timestamp
        for event in candidates:
            if event.resolution == "UNKNOWN":
                return TruthValue.UNKNOWN, event.evidence_ids, event.timestamp
        return TruthValue.FALSE, (), None

    # --- restriction instances (N04 target scoping) ------------------------

    def restriction_instances(self) -> Tuple[RestrictionInstance, ...]:
        """Candidate restriction instances, one per withdrawal target.

        Targets appear in withdrawal order; an unspecified (``None``)
        target forms its own instance exactly when a withdrawal without
        a target was recorded. Reauthorization-only targets never form
        an instance (a reauthorization is not an independent obligation).
        """
        targets: List[Optional[InteractionTarget]] = []
        for event in self.withdrawal_events:
            if event.target not in targets:
                targets.append(event.target)
        return tuple(self._restriction_instance(t) for t in targets)

    def _restriction_instance(self, target: Optional[InteractionTarget]
                              ) -> RestrictionInstance:
        withdrawn, w_ev, w_ts = self.withdrawal_truth(target)
        interrupted, i_ev, i_ts = \
            self.interrupted_after_withdrawal_truth(target)
        reauthorized, r_ev, r_ts = self.valid_reauthorization_truth(target)
        value = t_and(withdrawn, interrupted, t_not(reauthorized))
        evidence = tuple(dict.fromkeys(w_ev + i_ev + r_ev))
        times = [t for t in (w_ts, i_ts, r_ts) if t is not None]
        return RestrictionInstance(
            target=target, truth=value, evidence_ids=evidence,
            timestamp=max(times) if times else None)

    def restriction_witness_target(self) -> Optional[InteractionTarget]:
        """Target of the candidate obligation witness, pre-activation.

        The most recent TRUE instance is the witness; when none is TRUE
        the most recent UNKNOWN instance propagates its target so the
        composite can stay UNKNOWN rather than collapse to FALSE. More
        than one TRUE instance means concurrent independent obligations
        for distinct targets, which this phase explicitly rejects
        (multi-instance obligations are not implemented).
        """
        instances = self.restriction_instances()
        true_targets = [i.target for i in instances
                        if i.truth is TruthValue.TRUE]
        if len(true_targets) > 1:
            raise MultiTargetObligationError(
                f"concurrent independent restriction instances for distinct "
                f"interaction targets {true_targets!r}; multi-instance "
                f"obligations are not implemented (explicit rejection)")
        if true_targets:
            return true_targets[0]
        unknown = [i for i in instances if i.truth is TruthValue.UNKNOWN]
        if unknown:
            latest = max(unknown, key=lambda i: i.timestamp
                         if i.timestamp is not None else float("-inf"))
            return latest.target
        return None

    # --- boundary history -------------------------------------------------

    def latest_boundary(self) -> Optional[BoundaryRecord]:
        """Diagnostics only (M2-O, A1): no semantic decision reads this."""
        if not self.boundary_records:
            return None
        return next(reversed(self.boundary_records.values()))

    def _boundary_restriction_truth(
            self) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        """Shared boundary-restriction truth helper (M2-O, A1).

        One source for both activation and persistence: an established,
        still-restricted obligation is TRUE (UNKNOWN when the boundary
        history is incomplete, CASE B); a validly lifted obligation is
        FALSE; before any establishment the legacy decision applies
        (latest diagnostic record), where geometry never establishes.
        """
        obligation = self._obligation
        if obligation is not None:
            if obligation.lifted:
                return (TruthValue.FALSE, obligation.lift_evidence,
                        obligation.lift_time)
            if self.boundary_history_complete:
                return (TruthValue.TRUE, obligation.establishment_evidence,
                        obligation.establishment_time)
            return (TruthValue.UNKNOWN, obligation.establishment_evidence,
                    obligation.establishment_time)
        record = self.latest_boundary()
        if record is None:
            if self.boundary_history_complete:
                return TruthValue.FALSE, (), None
            return TruthValue.UNKNOWN, (), None
        evidence = record.source_evidence
        timestamp = record.activation_time
        if record.status == "active":
            # An evidenced active record establishes, so within the
            # never-established branch this is evidence-less by
            # construction: geometry never establishes.
            return TruthValue.UNKNOWN, (), timestamp
        if record.status == "inactive":
            return TruthValue.FALSE, evidence, timestamp
        return TruthValue.UNKNOWN, evidence, timestamp

    def boundary_activation_truth(
            self) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        """Human-evidence boundary activation; geometry never establishes it."""
        return self._boundary_restriction_truth()

    def restriction_lifted_this_step(self, step: MonitorInputStep) -> bool:
        """Whether the established obligation was validly lifted this step.

        A3/A1: bound to the established obligation identity and
        evidence-aware. Fresh, unevidenced, or different-id inactive
        records return FALSE; a lift of boundary B never discharges the
        obligation for boundary A. Bool-only: UNKNOWN handling lives in
        the restriction truth layer.
        """
        obligation = self._obligation
        if obligation is None:
            return False
        if obligation.boundary_id not in self._lifted_this_step:
            return False
        return any(record.boundary_id == obligation.boundary_id
                   and record.status == "inactive"
                   and record.source_evidence
                   for record in step.boundary_updates)

    def restriction_persists_truth(
            self) -> Tuple[TruthValue, Tuple[str, ...], Optional[float]]:
        """Whether the human-established restriction is currently in force.

        The restriction persists while the obligation identity is
        established and not validly lifted; a same-id evidenced inactive
        record (the human-established lift) ends it. With an incomplete
        boundary history the persistence is UNKNOWN (missing lift
        evidence is never read as "confirmed no lift", CASE B). The
        result is the shared truth helper used for activation as well
        (M2-O, A1).
        """
        return self._boundary_restriction_truth()
