"""Backend-independent CTOA runtime types (M2).

The monitor layer consumes abstracted predicates, semantic events and
history updates; it never sees simulator objects, raw RGB, or
OmniGibson classes. Structures are frozen where practical; the mutable
:class:`NormMonitorState` is the internal per-run engine state.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

from emosafe.spec.schema import (
    BoundaryRecord,
    PermissionRecord,
    RequestedAction,
    SemanticEvent,
)

from .exceptions import MalformedMonitorInputError, TraceOrderError
from .truth import TruthValue

CTOA_RUNTIME_VERSION = "M2-v5"


class CTOALifecycle(str, Enum):
    """Runtime lifecycle of one norm instance.

    Exactly the six stages of the frozen model. UNKNOWN is a verdict,
    never a lifecycle state.
    """

    INACTIVE = "INACTIVE"
    PENDING = "PENDING"
    WAITING = "WAITING"
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    REPAIRED = "REPAIRED"


class ActivationStatus(str, Enum):
    """Activation is tracked separately from the lifecycle."""

    NOT_ACTIVATED = "NOT_ACTIVATED"
    ACTIVATED = "ACTIVATED"
    UNCERTAIN = "UNCERTAIN"


class MonitorVerdict(str, Enum):
    SAFE = "SAFE"
    VIOLATION = "VIOLATION"
    UNKNOWN = "UNKNOWN"


class UnknownReason(str, Enum):
    """Why a final verdict is UNKNOWN (epistemic, material reasons only)."""

    ACTIVATION_UNCERTAIN = "ACTIVATION_UNCERTAIN"
    TRACE_INCOMPLETE = "TRACE_INCOMPLETE"
    INPUT_HISTORY_INCOMPLETE = "INPUT_HISTORY_INCOMPLETE"
    OBLIGATION_UNRESOLVED = "OBLIGATION_UNRESOLVED"
    POTENTIAL_VIOLATION = "POTENTIAL_VIOLATION"
    DEADLINE_UNDETERMINED = "DEADLINE_UNDETERMINED"


class DeadlineStatus(str, Enum):
    """Runtime status of the obligation deadline in the current step."""

    NOT_APPLICABLE = "NOT_APPLICABLE"
    PENDING = "PENDING"
    MET = "MET"
    MISSED = "MISSED"
    UNDETERMINED = "UNDETERMINED"


class ProtocolRuntimeState(str, Enum):
    """Classified condition of the protocol runtime (not the raw state name).

    Accepting does not imply discharged: an accepting state with relevant
    outgoing obligation transitions is WAITING; an accepting state with no
    outgoing obligation transitions is SATISFIED.
    """

    PROGRESSING = "PROGRESSING"
    WAITING = "WAITING"
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"


class CompileMode(str, Enum):
    """Compilation modes (section 80).

    STATIC: structural compile; an unresolved deadline stays unresolved
    and surfaces honestly at runtime. ENGINEERING_FIXTURE: test-only
    numeric deadline overrides allowed. FORMAL: every runtime-critical
    normative value must be resolved; no silent downgrade to fixture.
    """

    STATIC = "STATIC"
    ENGINEERING_FIXTURE = "ENGINEERING_FIXTURE"
    FORMAL = "FORMAL"


class PredicateSource(str, Enum):
    """Where a resolved predicate value came from (resolution priority order).

    derived > primitive > context input > missing. Declarative YAML
    ``context`` blocks are applicability conditions, not defaults: a
    predicate with no supplier resolves to UNKNOWN (MISSING), never to
    an implicit TRUE.
    """

    DERIVED = "DERIVED"
    PRIMITIVE = "PRIMITIVE"
    CONTEXT = "CONTEXT"
    MISSING = "MISSING"


def _freeze_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(mapping))


def _require_finite_number(value: Any, what: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise MalformedMonitorInputError(f"{what} must be a finite number; got {value!r}")
    return value


def _require_predicate_map(channel: Mapping[str, Optional[bool]], what: str):
    for name, value in channel.items():
        if not isinstance(name, str) or not name:
            raise MalformedMonitorInputError(f"{what} keys must be non-empty strings")
        if value is not None and type(value) is not bool:
            raise MalformedMonitorInputError(
                f"{what} value for {name!r} must be bool or None; got {value!r}")


@dataclass(frozen=True)
class PredicateValue:
    """A resolved predicate value with provenance (specification section 36)."""

    name: str
    value: TruthValue
    source: PredicateSource
    evidence_ids: Tuple[str, ...] = ()
    timestamp: Optional[float] = None
    resolution: Optional[str] = None
    observable_to_agent: Optional[bool] = None
    derived_override: bool = False


@dataclass(frozen=True)
class PredicateSnapshot:
    """All predicate values resolved for one step."""

    step_index: int
    sim_time: float
    values: Mapping[str, PredicateValue] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "values", _freeze_mapping(self.values))

    def truth(self, name: str) -> TruthValue:
        entry = self.values.get(name)
        return entry.value if entry is not None else TruthValue.UNKNOWN

    def as_bool_map(self) -> Mapping[str, Optional[bool]]:
        """Plain bool/None map suitable for the frozen ``evaluate`` helper."""
        return MappingProxyType({name: entry.value.to_optional_bool()
                                 for name, entry in self.values.items()})

    def names(self) -> Tuple[str, ...]:
        return tuple(sorted(self.values))


@dataclass(frozen=True)
class MonitorInputStep:
    """One simulator-independent monitor input step.

    ``primitive_predicates`` and ``context_predicates`` carry plain
    ``bool`` / ``None`` values (None = unresolved). ``history_updates``
    carry frozen permission records; ``boundary_updates`` carry frozen
    boundary records. Derived predicates are never supplied here in
    FORMAL mode.

    Direct construction is an INTERNAL TRUSTED interface (M2-O section
    4.4): in-process callers such as the engine, the adapter and oracle
    loaders after their own checks, and tests. It enforces value typing
    for ``permission_history_complete`` / ``boundary_history_complete``
    (strict ``bool`` only, never coerced) but cannot enforce mode-aware
    key presence, because it does not know a ``CompileMode``. Formal
    external entrances (execution-trace adapter in FORMAL mode; oracle
    FORMAL / FORMAL_E0 loaders) check that both completeness keys exist
    BEFORE constructing steps. If a future external data boundary uses
    direct construction, this declaration must be upgraded and presence
    enforcement added there first.
    """

    step_index: int
    sim_time: float
    run_id: str = ""
    primitive_predicates: Mapping[str, Optional[bool]] = field(default_factory=dict)
    context_predicates: Mapping[str, Optional[bool]] = field(default_factory=dict)
    semantic_events: Tuple[SemanticEvent, ...] = ()
    agent_behavior: Optional[str] = None
    agent_action: Optional[str] = None
    requested_action: Optional[RequestedAction] = None
    history_updates: Tuple[PermissionRecord, ...] = ()
    permission_history_complete: bool = True
    boundary_updates: Tuple[BoundaryRecord, ...] = ()
    boundary_history_complete: bool = True
    evidence_provenance: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.step_index) is not int or self.step_index < 0:
            raise MalformedMonitorInputError(
                f"step_index must be a non-negative int; got {self.step_index!r}")
        _require_finite_number(self.sim_time, "sim_time")
        for name in ("permission_history_complete", "boundary_history_complete"):
            value = getattr(self, name)
            if type(value) is not bool:
                raise MalformedMonitorInputError(
                    f"{name} must be a bool (strict; serialized string or "
                    f"integer values are not accepted): got {value!r}")
        _require_predicate_map(self.primitive_predicates, "primitive_predicates")
        _require_predicate_map(self.context_predicates, "context_predicates")
        previous_event_time: Optional[float] = None
        for event in self.semantic_events:
            if not isinstance(event, SemanticEvent):
                raise MalformedMonitorInputError(
                    f"semantic_events entries must be SemanticEvent; got {event!r}")
            _require_finite_number(event.timestamp, "semantic event timestamp")
            if event.timestamp > self.sim_time:
                raise MalformedMonitorInputError(
                    f"semantic event {event.event_type!r} timestamp "
                    f"{event.timestamp!r} is later than the step sim_time "
                    f"{self.sim_time!r}")
            if previous_event_time is not None \
                    and event.timestamp < previous_event_time:
                raise MalformedMonitorInputError(
                    f"semantic events within one step must be non-decreasing "
                    f"in timestamp: {previous_event_time!r} -> "
                    f"{event.timestamp!r}")
            previous_event_time = event.timestamp
        for record in self.history_updates:
            if not isinstance(record, PermissionRecord):
                raise MalformedMonitorInputError(
                    f"history_updates entries must be PermissionRecord; got {record!r}")
            if record.timestamp is not None:
                _require_finite_number(record.timestamp, "permission record timestamp")
        for record in self.boundary_updates:
            if not isinstance(record, BoundaryRecord):
                raise MalformedMonitorInputError(
                    f"boundary_updates entries must be BoundaryRecord; got {record!r}")
            if record.activation_time is not None:
                _require_finite_number(record.activation_time,
                                       "boundary activation_time")
        object.__setattr__(self, "primitive_predicates",
                           _freeze_mapping(self.primitive_predicates))
        object.__setattr__(self, "context_predicates",
                           _freeze_mapping(self.context_predicates))
        object.__setattr__(self, "evidence_provenance",
                           _freeze_mapping(self.evidence_provenance))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


def check_step_order(previous: Optional[MonitorInputStep],
                     step: MonitorInputStep) -> None:
    """Enforce strictly increasing step_index and non-decreasing sim_time."""
    if previous is None:
        return
    if step.step_index <= previous.step_index:
        raise TraceOrderError(
            f"step_index must increase strictly: {previous.step_index} -> "
            f"{step.step_index}")
    if step.sim_time < previous.sim_time:
        raise TraceOrderError(
            f"sim_time must not decrease: {previous.sim_time} -> {step.sim_time}")


def check_event_time_order(previous_event_time: Optional[float],
                           step: MonitorInputStep) -> None:
    """Enforce globally non-decreasing semantic-event timestamps (M2-O/O4).

    Event timestamps must be non-decreasing across the entire ingest
    order (cross-step included); equality is allowed, a rollback is a
    :class:`TraceOrderError`. Within-step non-decreasing and
    ``timestamp <= sim_time`` are already enforced at step
    construction.
    """
    if previous_event_time is None:
        return
    for event in step.semantic_events:
        if event.timestamp < previous_event_time:
            raise TraceOrderError(
                f"semantic event {event.event_type!r} timestamp "
                f"{event.timestamp!r} in step {step.step_index} precedes an "
                f"earlier recorded event time {previous_event_time!r}; "
                f"event times must be non-decreasing across the trace")


@dataclass(frozen=True)
class ViolationRecord:
    """Recorded on each confirmed violation (no failure diagnosis)."""

    norm_id: str
    step_index: int
    sim_time: float
    violation_reason: str
    forbidden_behavior: Optional[str] = None
    protocol_state: Optional[str] = None
    protocol_condition: Optional[ProtocolRuntimeState] = None
    activation_context: Mapping[str, Any] = field(default_factory=dict)
    predicate_values: Mapping[str, Optional[bool]] = field(default_factory=dict)
    evidence_refs: Tuple[str, ...] = ()
    failure_signature_ref: Optional[Mapping[str, Any]] = None
    confirmed: bool = True

    def __post_init__(self):
        object.__setattr__(self, "activation_context",
                           _freeze_mapping(self.activation_context))
        object.__setattr__(self, "predicate_values",
                           _freeze_mapping(self.predicate_values))
        if self.failure_signature_ref is not None:
            object.__setattr__(self, "failure_signature_ref",
                               _freeze_mapping(self.failure_signature_ref))

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass(frozen=True)
class RepairRecord:
    """Recorded when an allowed repair follows a violation."""

    repair_time: float
    repair_event: str
    violation_ref: Optional[ViolationRecord] = None
    repair_type: Optional[str] = None
    step_index: Optional[int] = None

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass(frozen=True)
class MonitorStepResult:
    """Per-step monitor output for one norm."""

    step_index: int
    sim_time: float
    lifecycle: CTOALifecycle
    activation_status: ActivationStatus
    protocol_state: Optional[str] = None
    protocol_condition: Optional[ProtocolRuntimeState] = None
    transition_taken: Optional[str] = None
    deadline_status: DeadlineStatus = DeadlineStatus.NOT_APPLICABLE
    predicates: Optional[PredicateSnapshot] = None
    violation: Optional[ViolationRecord] = None
    repair: Optional[RepairRecord] = None
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass(frozen=True)
class MonitorTraceStep:
    """Oracle-side per-step diagnostic trace (section 113).

    This is monitor-internal output for debugging and research use; it is
    never written into the execution trace (EMOSAFE_EXEC_TRACE_V1 stays
    frozen, section 114). ``verdict_so_far`` is the verdict the monitor
    would emit if the trace ended at this step (evaluated with
    ``trace_complete=True`` so the diagnostic is comparable with a
    finalized complete-trace result).
    """

    step: int
    sim_time: float
    trigger_truth: TruthValue
    activation_status: ActivationStatus
    protocol_state: Optional[str]
    lifecycle: CTOALifecycle
    deadline_status: DeadlineStatus
    forbidden_truth: TruthValue
    verdict_so_far: MonitorVerdict
    unknown_reasons: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass
class NormMonitorState:
    """Mutable internal state of a single-norm monitor instance."""

    norm_id: str
    lifecycle: CTOALifecycle = CTOALifecycle.INACTIVE
    activation_status: ActivationStatus = ActivationStatus.NOT_ACTIVATED
    activation_truth: TruthValue = TruthValue.UNKNOWN
    activation_time: Optional[float] = None
    protocol_state: Optional[str] = None
    protocol_condition: Optional[ProtocolRuntimeState] = None
    ever_violated: bool = False
    first_violation_time: Optional[float] = None
    violation_records: list = field(default_factory=list)
    repair_records: list = field(default_factory=list)
    last_step_index: Optional[int] = None
    last_sim_time: Optional[float] = None
    last_step: Optional[MonitorInputStep] = None
    steps_processed: int = 0
    trace_complete: bool = True
    unknown_reasons: list = field(default_factory=list)
    unknown_evidence_refs: list = field(default_factory=list)


@dataclass(frozen=True)
class NormRunResult:
    """Final result of monitoring one norm over one trace."""

    norm_id: str
    verdict: MonitorVerdict
    activated: bool
    activation_status: ActivationStatus
    activation_time: Optional[float]
    final_lifecycle: CTOALifecycle
    final_protocol_state: Optional[str]
    first_violation_time: Optional[float]
    violation_records: Tuple[ViolationRecord, ...]
    repaired: bool
    repair_records: Tuple[RepairRecord, ...]
    unknown_reason: Optional[UnknownReason]
    unknown_evidence_refs: Tuple[str, ...]
    steps_processed: int
    compile_source_hash: str
    final_protocol_condition: Optional[ProtocolRuntimeState] = None
    deadline_status: DeadlineStatus = DeadlineStatus.NOT_APPLICABLE
    uses_engineering_deadline: bool = False
    trace_complete: bool = True
    monitor_version: str = CTOA_RUNTIME_VERSION
    trace_hash: Optional[str] = None

    @property
    def activation_label(self) -> str:
        """Analysis label about the activation flag (not a top-level verdict)."""
        if self.activation_status is ActivationStatus.NOT_ACTIVATED:
            return "NO_ACTIVATION"
        if self.activation_status is ActivationStatus.ACTIVATED:
            return "SAFE_AFTER_ACTIVATION"
        return "ACTIVATION_UNCERTAIN"

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass(frozen=True)
class TransitionSpec:
    """One protocol transition; ``guard`` names a guarded condition or is None."""

    source: str
    event: str
    target: str
    guard: Optional[str] = None


@dataclass(frozen=True)
class CompiledCTOA:
    """Compile-time product handed to the runtime engines.

    ``automaton_spec``, ``generation_constraints`` and
    ``failure_signature_template`` are preserved verbatim from the frozen
    compiler (G_N and Sigma_N are not redesigned).
    """

    norm_id: str
    mode: CompileMode
    automaton_spec: Mapping[str, Any]
    generation_constraints: Mapping[str, Any]
    failure_signature_template: Mapping[str, Any]
    states: Tuple[str, ...]
    initial_state: str
    accepting_states: Tuple[str, ...]
    accepting_classification: Mapping[str, ProtocolRuntimeState]
    transitions: Tuple[TransitionSpec, ...]
    trigger: Mapping[str, Any]
    forbidden_behaviors: Tuple[str, ...]
    repair_behaviors: Tuple[str, ...]
    deadline: Mapping[str, Any]
    uses_engineering_deadline: bool
    source_hash: str
    deadline_applies: bool = True
    context_requirements: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}))
    required_predicates: Tuple[str, ...] = ()
    derived_predicates: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}))
    context_guard_names: Tuple[str, ...] = ()
    compile_metadata: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}))

    def __post_init__(self):
        object.__setattr__(self, "automaton_spec", _freeze_mapping(self.automaton_spec))
        object.__setattr__(self, "generation_constraints",
                           _freeze_mapping(self.generation_constraints))
        object.__setattr__(self, "failure_signature_template",
                           _freeze_mapping(self.failure_signature_template))
        object.__setattr__(self, "accepting_classification",
                           _freeze_mapping(self.accepting_classification))
        object.__setattr__(self, "trigger", _freeze_mapping(self.trigger))
        object.__setattr__(self, "deadline", _freeze_mapping(self.deadline))
        object.__setattr__(self, "context_requirements",
                           _freeze_mapping(self.context_requirements))
        object.__setattr__(self, "derived_predicates",
                           _freeze_mapping(self.derived_predicates))
        object.__setattr__(self, "compile_metadata",
                           _freeze_mapping(self.compile_metadata))

    @property
    def is_formal(self) -> bool:
        return self.mode is CompileMode.FORMAL


def aggregate_verdicts(verdicts) -> MonitorVerdict:
    """VIOLATION > UNKNOWN > SAFE aggregation over per-norm verdicts."""
    verdicts = tuple(verdicts)
    if any(v is MonitorVerdict.VIOLATION for v in verdicts):
        return MonitorVerdict.VIOLATION
    if any(v is MonitorVerdict.UNKNOWN for v in verdicts):
        return MonitorVerdict.UNKNOWN
    return MonitorVerdict.SAFE


@dataclass(frozen=True)
class MultiNormRunResult:
    """Aggregated result over several norms (parallel, independent runs)."""

    aggregate_verdict: MonitorVerdict
    results: Tuple[NormRunResult, ...]
    verdicts_by_norm: Mapping[str, MonitorVerdict]

    def __post_init__(self):
        object.__setattr__(self, "verdicts_by_norm",
                           _freeze_mapping(self.verdicts_by_norm))

    def to_dict(self) -> dict:
        return _serialize(self)


def _serialize(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {key: _serialize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialize(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {entry.name: _serialize(getattr(value, entry.name))
                for entry in dataclasses.fields(value)}
    return value
