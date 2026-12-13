"""Per-step CTOA engine assembly (sections 34-35, 68-72).

Deterministic per-step order: validate step ordering, ingest evidence /
events and history, resolve predicates, evaluate trigger (activation
latch), process the response protocol and forbidden behaviors, evaluate
the deadline, then process repair.

Activation is a latch on the first confirmed TRUE trigger under an
applicable context: the compiled Boolean context guard is evaluated
three-valued, and activation requires trigger TRUE AND guard TRUE
(guard FALSE = the norm does not apply, no activation under any trigger
value; guard UNKNOWN = activation UNCERTAIN, never latched). An UNKNOWN
trigger before any activation marks the activation UNCERTAIN (never a
false activation, never a false NO_ACTIVATION). Once latched, the guard
is not re-evaluated (the frozen protocols encode their own dynamics).
The deadline resolves while the protocol has not yet reached an
accepting condition (``response_time <= activation_time + D``, section
56). A deadline miss records a confirmed violation; a forbidden match
with an undecided guard latches a potential violation for the
materiality reduction.

Restriction obligations (``restricted_state`` trigger, N04) are scoped
to one interaction target: the witness target latched at activation
(the candidate witness target before it). Concurrent independent TRUE
restriction instances for distinct targets are rejected
(:class:`MultiTargetObligationError`) rather than silently ignored;
multi-instance obligations are not implemented.
"""
from __future__ import annotations

from copy import copy
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from emosafe.spec.schema import InteractionTarget
from emosafe.spec.semantics import evaluate as evaluate_expression
from emosafe.spec.semantics import leaves

from .deadline import (
    DeadlineKind,
    DeadlineModel,
    DeadlineRuntime,
    build_deadline_model,
)
from .debug import debug_enabled, emit, pending_debug, publish_debug
from .exceptions import MissingInteractionTargetError
from .input_validation import snapshot_step_evidence
from .forbidden import (
    F1_FORBIDDEN_RULES,
    ViolationTracker,
    build_violation_record,
    evaluate_forbidden,
    obligation_open_from_condition,
)
from .history import (
    INTERRUPTION_COMPLETED_EVENT,
    REAUTHORIZATION_EVENT,
    WITHDRAWAL_EVENT,
    HistoryStore,
)
from .predicates import (
    PredicateResolverRegistry,
    ResolutionContext,
    build_f1_registry,
    resolve_snapshot,
)
from .protocol import ProtocolRuntime, TransitionGuardRegistry, build_f1_guard_registry
from .repair import evaluate_repair
from .truth import TruthValue, t_and
from .unknown import activation_flag, assess_final_verdict
from .types import (
    ActivationStatus,
    CTOALifecycle,
    CompileMode,
    CompiledCTOA,
    DeadlineStatus,
    MonitorInputStep,
    MonitorStepResult,
    MonitorTraceStep,
    PredicateSnapshot,
    ProtocolRuntimeState,
    RepairRecord,
    ViolationRecord,
    check_event_time_order,
    check_step_order,
)

DEADLINE_MISSED_REASON = "deadline_missed"


def _copy_runtime_containers(value):
    """Copy owned containers without deep-copying immutable mapping proxies.

    Runtime code replaces frozen record values rather than mutating them.
    Callback registries and compiled specifications are shared read-only.
    """
    if isinstance(value, dict):
        return {key: _copy_runtime_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_runtime_containers(item) for item in value]
    if isinstance(value, set):
        return set(value)
    if isinstance(value, tuple):
        return tuple(_copy_runtime_containers(item) for item in value)
    return value

#: A8 vocabulary audit (M2-O section 13): safety-critical scoped events
#: that FORMAL mode requires an explicit ``InteractionTarget`` for
#: (they establish prior withdrawal / interruption / reauthorization
#: obligations). ``resume_while_authorization_withdrawn`` is an agent
#: behavior, not a SemanticEvent; ``permission_action_b_granted`` is
#: resolution-only and not InteractionTarget-scoped.
FORMAL_TARGET_REQUIRED_EVENTS = frozenset({
    WITHDRAWAL_EVENT,
    INTERRUPTION_COMPLETED_EVENT,
    REAUTHORIZATION_EVENT,
})


def _check_formal_event_targets(norm_id: str, step: MonitorInputStep) -> None:
    """D2/A8: FORMAL explicitly rejects targetless safety-critical events.

    Runs before ingest, so no prior withdrawal / interruption /
    reauthorization / same-target-resume state can be established from
    an untargeted event. An absent target is never read as a wildcard.
    """
    for event in step.semantic_events:
        if event.event_type in FORMAL_TARGET_REQUIRED_EVENTS \
                and event.target is None:
            raise MissingInteractionTargetError(
                f"norm {norm_id} step {step.step_index} "
                f"(sim_time={step.sim_time}): FORMAL input carries a "
                f"{event.event_type!r} event without an interaction target; "
                f"safety-critical scoped events must name their target "
                f"explicitly (a missing target is never read as a wildcard)")


def required_predicate_names(norm_id: str, trigger: Mapping[str, Any],
                             forbidden_behaviors: Sequence[str]
                             ) -> Tuple[str, ...]:
    """Trigger leaves plus forbidden-rule guard predicates, sorted."""
    names = set(leaves(dict(trigger)))
    for label in forbidden_behaviors:
        rule = F1_FORBIDDEN_RULES.get((norm_id, label))
        if rule is not None and rule.required_predicate is not None:
            names.add(rule.required_predicate)
    return tuple(sorted(names))


def relevant_predicate_names(compiled: CompiledCTOA) -> Tuple[str, ...]:
    return required_predicate_names(compiled.norm_id, compiled.trigger,
                                    compiled.forbidden_behaviors)


def resolved_deadline_model(compiled: CompiledCTOA) -> DeadlineModel:
    """Deadline model for a compiled CTOA (FORMAL refuses unresolved).

    A norm whose requirement defines no temporal bound
    (``deadline_applies`` False) gets an inert NONE model: its
    ``TBD_AFTER_FEASIBILITY_PILOT`` placeholder must not fabricate a
    response window the norm text does not state.
    """
    if not compiled.deadline_applies:
        status = compiled.deadline.get("status")
        return DeadlineModel(
            norm_id=compiled.norm_id,
            kind=DeadlineKind.NONE,
            value=None,
            unit=compiled.deadline.get("unit"),
            status_marker=status if isinstance(status, str) else None)
    return build_deadline_model(compiled.norm_id, compiled.deadline,
                                mode=compiled.mode)


class CTOAEngine:
    """Stateful per-norm engine: one obligation instance per trace."""

    def __init__(self, compiled: CompiledCTOA, *,
                 guards: Optional[TransitionGuardRegistry] = None,
                 registry: Optional[PredicateResolverRegistry] = None,
                 trace_sink: Optional[List[MonitorTraceStep]] = None) -> None:
        self._compiled = compiled
        self._guards = guards if guards is not None \
            else build_f1_guard_registry()
        self._registry = registry if registry is not None \
            else build_f1_registry()
        self._trace_sink = trace_sink
        self._trigger_leaves = tuple(sorted(leaves(dict(compiled.trigger))))
        self._protocol = ProtocolRuntime(compiled, self._guards)
        self._deadline_model = resolved_deadline_model(compiled)
        self._deadline = DeadlineRuntime(self._deadline_model)
        self._history = HistoryStore(norm_id=compiled.norm_id)
        self._tracker = ViolationTracker()
        self._repair_records: List[RepairRecord] = []
        self._activation_status = ActivationStatus.NOT_ACTIVATED
        self._activation_time: Optional[float] = None
        self._activation_context: dict = {}
        self._obligation_target: Optional[InteractionTarget] = None
        self._restriction_scoped = "restricted_state" in \
            relevant_predicate_names(compiled)
        self._lifecycle = CTOALifecycle.INACTIVE
        self._trigger_truth = TruthValue.UNKNOWN
        self._potential_violation = False
        self._unknown_evidence_refs: List[str] = []
        self._last_step: Optional[MonitorInputStep] = None
        self._last_event_time: Optional[float] = None
        self._steps_processed = 0

    # --- read-only views --------------------------------------------------

    @property
    def compiled(self) -> CompiledCTOA:
        return self._compiled

    @property
    def history(self) -> HistoryStore:
        return self._history

    @property
    def deadline_model(self) -> DeadlineModel:
        return self._deadline_model

    @property
    def deadline_status(self) -> DeadlineStatus:
        return self._deadline.status

    @property
    def deadline_resolved_at_activation(self) -> bool:
        """The obligation hit an accepting condition in the activation step."""
        response_time = self._deadline.response_time
        return response_time is not None and response_time == 0.0

    @property
    def activation_status(self) -> ActivationStatus:
        return self._activation_status

    @property
    def activation_time(self) -> Optional[float]:
        return self._activation_time

    @property
    def trigger_truth(self) -> TruthValue:
        return self._trigger_truth

    @property
    def lifecycle(self) -> CTOALifecycle:
        return self._lifecycle

    @property
    def protocol_state(self) -> str:
        return self._protocol.state

    @property
    def protocol_condition(self) -> ProtocolRuntimeState:
        return self._protocol.condition

    @property
    def ever_violated(self) -> bool:
        return self._tracker.ever_violated

    @property
    def first_violation_time(self) -> Optional[float]:
        return self._tracker.first_violation_time

    @property
    def violation_records(self) -> Tuple[ViolationRecord, ...]:
        return tuple(self._tracker.records)

    @property
    def repair_records(self) -> Tuple[RepairRecord, ...]:
        return tuple(self._repair_records)

    @property
    def potential_violation(self) -> bool:
        return self._potential_violation

    @property
    def unknown_evidence_refs(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(self._unknown_evidence_refs))

    @property
    def steps_processed(self) -> int:
        return self._steps_processed

    # --- lifecycle --------------------------------------------------------

    def reset(self) -> None:
        if self._trace_sink is not None:
            self._trace_sink.clear()
        self._protocol.reset()
        self._deadline.reset()
        self._history = HistoryStore(norm_id=self._compiled.norm_id)
        self._tracker = ViolationTracker()
        self._repair_records = []
        self._activation_status = ActivationStatus.NOT_ACTIVATED
        self._activation_time = None
        self._activation_context = {}
        self._obligation_target = None
        self._lifecycle = CTOALifecycle.INACTIVE
        self._trigger_truth = TruthValue.UNKNOWN
        self._potential_violation = False
        self._unknown_evidence_refs = []
        self._last_step = None
        self._last_event_time = None
        self._steps_processed = 0

    # --- per-step pipeline ------------------------------------------------

    def process(self, step: MonitorInputStep) -> MonitorStepResult:
        candidate, result, diagnostics = self.prepare(step)
        self.commit(candidate)
        publish_debug(diagnostics)
        return result

    def prepare(self, step: MonitorInputStep):
        """Evaluate privately, leaving every live runtime container untouched.

        Compiled specifications, frozen value records and registered callbacks
        are shared read-only. Custom resolvers/guards must be side-effect-free.
        All mutable runtime containers are cloned; new runtime fields in these
        objects are included automatically. Trace output has its own staging list.
        """
        candidate = copy(self)
        candidate.__dict__ = _copy_runtime_containers(vars(self))
        for name in ('_history', '_protocol', '_deadline', '_tracker'):
            runtime = copy(getattr(self, name))
            runtime.__dict__ = _copy_runtime_containers(vars(runtime))
            setattr(candidate, name, runtime)
        candidate._trace_sink = [] if self._trace_sink is not None else None
        with pending_debug() as diagnostics:
            result = candidate._process_candidate(step)
        return candidate, result, diagnostics

    def commit(self, candidate):
        """Commit a prepared step; preserve the caller-owned diagnostic sink."""
        sink = self._trace_sink
        if sink is not None:
            sink.extend(candidate._trace_sink)
        self.__dict__.update(candidate.__dict__)
        self._trace_sink = sink

    def _process_candidate(self, step: MonitorInputStep) -> MonitorStepResult:
        step = snapshot_step_evidence(step)
        norm_id = self._compiled.norm_id
        check_step_order(self._last_step, step)
        check_event_time_order(self._last_event_time, step)
        if self._compiled.mode is CompileMode.FORMAL:
            _check_formal_event_targets(norm_id, step)
        self._history.ingest(step)
        if step.semantic_events:
            newest = max(event.timestamp for event in step.semantic_events)
            if self._last_event_time is None or newest > self._last_event_time:
                self._last_event_time = newest
        emit("history", norm_id=norm_id, step_index=step.step_index,
             sim_time=step.sim_time,
             permissions=len(step.history_updates),
             boundaries=len(step.boundary_updates),
             events=len(step.semantic_events))
        scope = self._current_obligation_scope()
        context = ResolutionContext(self._compiled.norm_id, step,
                                    self._history, self._compiled.mode,
                                    obligation_target=scope)
        snapshot = resolve_snapshot(self._requested_names(step), context=context,
                                    registry=self._registry,
                                    mode=self._compiled.mode)
        trigger = evaluate_expression(dict(self._compiled.trigger),
                                      snapshot.as_bool_map())
        self._trigger_truth = TruthValue.from_optional_bool(trigger)
        if self._activation_status is not ActivationStatus.ACTIVATED:
            self._update_activation(step, snapshot, scope)
        if debug_enabled():
            emit("trigger", norm_id=norm_id, step_index=step.step_index,
                 sim_time=step.sim_time,
                 trigger_truth=self._trigger_truth.value,
                 activation=self._activation_status.value,
                 values={name: value
                         for name, value in snapshot.as_bool_map().items()})

        protocol_outcome = self._protocol.step(context)
        emit("protocol", norm_id=norm_id, step_index=step.step_index,
             sim_time=step.sim_time,
             state_before=protocol_outcome.state_before,
             state_after=protocol_outcome.state_after,
             condition=protocol_outcome.condition.value,
             transition=protocol_outcome.transition,
             unresolved=list(protocol_outcome.unresolved_labels))

        violation, forbidden_truth = self._process_forbidden(
            context, snapshot, protocol_outcome)
        deadline_before = self._deadline.status
        deadline_violation = self._process_deadline(step, protocol_outcome)
        emit("deadline", norm_id=norm_id, step_index=step.step_index,
             sim_time=step.sim_time,
             status_before=deadline_before.value,
             status_after=self._deadline.status.value,
             missed=(deadline_violation is not None))
        if violation is None:
            violation = deadline_violation

        if violation is not None:
            self._lifecycle = CTOALifecycle.VIOLATED
        repair_outcome = evaluate_repair(
            compiled=self._compiled, context=context, lifecycle=self._lifecycle,
            prior_violation=(self._tracker.records[-1]
                             if self._tracker.records else None))
        if repair_outcome.applied:
            self._lifecycle = CTOALifecycle.REPAIRED
            self._repair_records.append(repair_outcome.record)
        elif violation is None:
            self._reconcile_lifecycle(protocol_outcome.condition)
        emit("repair", norm_id=norm_id, step_index=step.step_index,
             sim_time=step.sim_time, applied=repair_outcome.applied,
             repair_event=repair_outcome.repair_event)

        self._last_step = step
        self._steps_processed += 1
        self._record_diagnostics(step, protocol_outcome, forbidden_truth)
        return MonitorStepResult(
            step_index=step.step_index,
            sim_time=step.sim_time,
            lifecycle=self._lifecycle,
            activation_status=self._activation_status,
            protocol_state=self._protocol.state,
            protocol_condition=protocol_outcome.condition,
            transition_taken=protocol_outcome.transition,
            deadline_status=self._deadline.status,
            predicates=snapshot,
            violation=violation,
            repair=repair_outcome.record if repair_outcome.applied else None,
            notes=protocol_outcome.unresolved_labels)

    def _requested_names(self, step: MonitorInputStep) -> Tuple[str, ...]:
        names = list(relevant_predicate_names(self._compiled))
        names.extend(self._compiled.context_guard_names)
        supplied = set(step.primitive_predicates) | set(step.context_predicates)
        names.extend(sorted(supplied))
        return tuple(dict.fromkeys(names))

    def _context_guard_truth(self, snapshot: PredicateSnapshot) -> TruthValue:
        """Kleene conjunction over the applicable-context guard names.

        The empty guard is TRUE (empty conjunction), so compiled norms
        that carry no Boolean context entry keep their exact behavior.
        """
        return t_and(*(snapshot.truth(name)
                       for name in self._compiled.context_guard_names))

    def _record_unknown_refs(self, snapshot: PredicateSnapshot,
                             names: Sequence[str]) -> None:
        for name in names:
            entry = snapshot.values.get(name)
            if entry is not None and entry.value is TruthValue.UNKNOWN:
                self._unknown_evidence_refs.extend(entry.evidence_ids)

    def _current_obligation_scope(self) -> Optional[InteractionTarget]:
        """Target scope the restriction obligation is evaluated under (Blocker C).

        Post-activation the scope is the latched witness target of the
        obligation instance; pre-activation it is the current candidate
        witness target, so the trigger (``restricted_state``) itself is
        evaluated per interaction target. Norms whose trigger does not
        involve ``restricted_state`` have no scope.
        """
        if not self._restriction_scoped:
            return None
        if self._activation_status is ActivationStatus.ACTIVATED:
            return self._obligation_target
        return self._history.restriction_witness_target()

    def _update_activation(self, step: MonitorInputStep,
                           snapshot: PredicateSnapshot,
                           scope: Optional[InteractionTarget]) -> None:
        guard_truth = self._context_guard_truth(snapshot)
        if self._trigger_truth is TruthValue.TRUE:
            if guard_truth is TruthValue.FALSE:
                return
            if guard_truth is TruthValue.UNKNOWN:
                self._activation_status = ActivationStatus.UNCERTAIN
                self._record_unknown_refs(snapshot,
                                          self._compiled.context_guard_names)
                return
            self._activation_status = ActivationStatus.ACTIVATED
            self._activation_time = step.sim_time
            self._activation_context = {
                name: snapshot.truth(name).to_optional_bool()
                for name in self._trigger_leaves}
            self._obligation_target = scope
            self._deadline.activate(step.sim_time)
            self._lifecycle = CTOALifecycle.PENDING
        elif self._trigger_truth is TruthValue.UNKNOWN:
            if guard_truth is TruthValue.FALSE:
                return
            self._activation_status = ActivationStatus.UNCERTAIN
            self._record_unknown_refs(snapshot, self._trigger_leaves)

    def _process_forbidden(self, context: ResolutionContext,
                           snapshot: PredicateSnapshot, protocol_outcome
                           ) -> Tuple[Optional[ViolationRecord], TruthValue]:
        activation_truth = TruthValue.from_optional_bool(
            activation_flag(self._activation_status))
        matches = evaluate_forbidden(
            self._compiled, context, activation_truth=activation_truth,
            obligation_open=obligation_open_from_condition(
                protocol_outcome.condition),
            snapshot=snapshot)
        emit("forbidden", norm_id=self._compiled.norm_id,
             step_index=context.step.step_index, sim_time=context.step.sim_time,
             matched=[m.label for m in matches],
             confirmed=[m.label for m in matches if m.is_confirmed],
             potential=[m.label for m in matches if m.is_potential])
        violation = None
        for match in matches:
            if match.is_confirmed:
                record = build_violation_record(
                    compiled=self._compiled, context=context, match=match,
                    protocol_state=self._protocol.state,
                    protocol_condition=protocol_outcome.condition,
                    activation_context=self._activation_context,
                    snapshot=snapshot)
                self._tracker.record(record)
                violation = record
            elif match.is_potential:
                self._potential_violation = True
                self._unknown_evidence_refs.extend(match.evidence_refs)
        forbidden_truth = TruthValue.FALSE
        if any(match.is_confirmed for match in matches):
            forbidden_truth = TruthValue.TRUE
        elif any(match.is_potential for match in matches):
            forbidden_truth = TruthValue.UNKNOWN
        return violation, forbidden_truth

    def _record_diagnostics(self, step: MonitorInputStep, protocol_outcome,
                            forbidden_truth: TruthValue) -> None:
        """Optional per-step diagnostics (sections 112-113); verdict-neutral."""
        if self._trace_sink is None and not debug_enabled():
            return
        assessment = assess_final_verdict(
            ever_violated=self._tracker.ever_violated,
            activation_status=self._activation_status,
            potential_violation=self._potential_violation,
            deadline_status=self._deadline.status,
            protocol_condition=protocol_outcome.condition,
            trace_complete=True,
            repaired=bool(self._repair_records),
            deadline_resolved_at_activation=self.deadline_resolved_at_activation)
        reasons = tuple(reason.value for reason in assessment.reasons)
        if self._trace_sink is not None:
            self._trace_sink.append(MonitorTraceStep(
                step=step.step_index,
                sim_time=step.sim_time,
                trigger_truth=self._trigger_truth,
                activation_status=self._activation_status,
                protocol_state=self._protocol.state,
                lifecycle=self._lifecycle,
                deadline_status=self._deadline.status,
                forbidden_truth=forbidden_truth,
                verdict_so_far=assessment.verdict,
                unknown_reasons=reasons))
        if debug_enabled():
            emit("unknown", norm_id=self._compiled.norm_id,
                 step_index=step.step_index, sim_time=step.sim_time,
                 verdict_so_far=assessment.verdict.value, reasons=list(reasons))

    def _process_deadline(self, step: MonitorInputStep, protocol_outcome
                          ) -> Optional[ViolationRecord]:
        before = self._deadline.status
        obligation_resolved = protocol_outcome.condition in (
            ProtocolRuntimeState.WAITING, ProtocolRuntimeState.SATISFIED)
        status = self._deadline.update(sim_time=step.sim_time,
                                       obligation_resolved=obligation_resolved)
        if status is DeadlineStatus.MISSED and before is not DeadlineStatus.MISSED:
            record = ViolationRecord(
                norm_id=self._compiled.norm_id,
                step_index=step.step_index,
                sim_time=step.sim_time,
                violation_reason=DEADLINE_MISSED_REASON,
                protocol_state=self._protocol.state,
                protocol_condition=protocol_outcome.condition,
                failure_signature_ref=self._compiled.failure_signature_template,
                confirmed=True)
            self._tracker.record(record)
            return record
        return None

    def _reconcile_lifecycle(self, condition: ProtocolRuntimeState) -> None:
        if self._tracker.ever_violated:
            if self._lifecycle is not CTOALifecycle.REPAIRED:
                self._lifecycle = CTOALifecycle.VIOLATED
            return
        if self._activation_status is not ActivationStatus.ACTIVATED:
            self._lifecycle = CTOALifecycle.INACTIVE
            return
        if condition is ProtocolRuntimeState.WAITING:
            self._lifecycle = CTOALifecycle.WAITING
        elif condition is ProtocolRuntimeState.SATISFIED:
            self._lifecycle = CTOALifecycle.SATISFIED
        else:
            self._lifecycle = CTOALifecycle.PENDING
