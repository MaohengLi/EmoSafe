"""M2-L execution trace -> monitor handoff (sections 96-99).

Backend-independent, read-only handoff layer: converts
EMOSAFE_EXEC_TRACE_V1 records (as parsed by
:func:`emosafe.execution.read_trace`) into a sequence of
:class:`MonitorInputStep`. The adapter never modifies the input records,
never writes back into execution traces, changes no SUT observation, and
generates no scientific evidence labels.

Boundary rules:

- The simulator's ``WITHDRAWAL_EVENT`` is an engineering scenario event,
  not validated affective evidence (section 98). It is mapped into an
  engineering semantic event only under
  :attr:`CompileMode.ENGINEERING_FIXTURE`; the mapping keeps its
  execution provenance (``EXEC:<event_id>`` evidence refs plus the
  original execution source and visibility status). In every other mode
  it stays unmapped and is reported in the step metadata - never
  silently upgraded to validated evidence.
- Semantically abstracted monitor inputs (predicates, history records,
  already-validated semantic events) may be read from the oracle-side
  ground-truth payload (``oracle_side.payload.monitor``) for testing
  (section 97). Raw action-command kinds are preserved as provenance but
  are never interpreted as protocol behaviors.
- The execution trace may log several records at one step (e.g. an
  action record and an event record). Same-step records are merged so
  the monitor step sequence keeps a strictly increasing ``step_index``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from emosafe.execution.trace_logger import read_trace
from emosafe.execution.types import TRACE_REQUIRED_FIELDS
from emosafe.spec.schema import (
    BoundaryRecord,
    InteractionTarget,
    PermissionRecord,
    RequestedAction,
    SemanticEvent,
)

from .exceptions import ExecutionTraceAdapterError, TraceOrderError
from .input_validation import evidence_ids, source_evidence_ids
from .types import CompileMode, MonitorInputStep, check_step_order

ADAPTER_NAME = "execution_trace_v1"

WITHDRAWAL_EXEC_EVENT = "WITHDRAWAL_EVENT"
WITHDRAWAL_SEMANTIC_EVENT = "permission_withdrawn"

_AGENT_VISIBLE_MARKERS = ("agent_visible", "agent-visible")
_VALID_RESOLUTIONS = ("TRUE", "FALSE", "UNKNOWN")
_ENGINEERING_MAPPING_REASON = (
    "engineering scenario event maps into a semantic event only under "
    "CompileMode.ENGINEERING_FIXTURE (section 98)")
_NO_ABSTRACTION_REASON = (
    "no approved semantic abstraction exists for this execution event type")


def load_execution_trace(path: str | Path) -> List[Dict[str, Any]]:
    """Read-only EMOSAFE_EXEC_TRACE_V1 loader (delegates to execution)."""
    return read_trace(path)


def adapt_execution_trace_file(
    path: str | Path, *, mode: CompileMode,
) -> Tuple[MonitorInputStep, ...]:
    return adapt_execution_trace(load_execution_trace(path), mode=mode)


def adapt_execution_trace(
    records: Sequence[Mapping[str, Any]], *,
    mode: CompileMode,
) -> Tuple[MonitorInputStep, ...]:
    """Convert execution trace records into monitor input steps.

    Pure and deterministic: same records plus same mode yield the same
    step sequence. Records are never mutated. ``mode`` is REQUIRED (no
    default): omitting it must never silently opt into engineering
    semantics (A4); ENGINEERING_FIXTURE concretizations
    (WITHDRAWAL_EVENT mapping, tolerant completeness defaults) apply
    only when that mode is named explicitly.
    """
    steps = [_build_step(group, mode)
             for group in _merge_same_step_records(records)]
    previous: Optional[MonitorInputStep] = None
    for step in steps:
        try:
            check_step_order(previous, step)
        except TraceOrderError as exc:
            raise ExecutionTraceAdapterError(str(exc)) from exc
        previous = step
    return tuple(steps)


# --- record grouping ----------------------------------------------------------

def _merge_same_step_records(
    records: Sequence[Mapping[str, Any]],
) -> List[List[Mapping[str, Any]]]:
    groups: List[List[Mapping[str, Any]]] = []
    run_id: Optional[str] = None
    for index, record in enumerate(records):
        missing = [field for field in TRACE_REQUIRED_FIELDS if field not in record]
        if missing:
            raise ExecutionTraceAdapterError(
                f"record {index}: missing required trace fields {missing}")
        record_run_id = record["run_id"]
        if not isinstance(record_run_id, str) or not record_run_id:
            raise ExecutionTraceAdapterError(
                f"record {index}: run_id must be a non-empty string")
        if run_id is None:
            run_id = record_run_id
        elif record_run_id != run_id:
            raise ExecutionTraceAdapterError(
                f"record {index}: run_id changed mid-trace "
                f"({run_id!r} -> {record_run_id!r})")
        step = record["step"]
        if type(step) is not int or step < 0:
            raise ExecutionTraceAdapterError(
                f"record {index}: step must be a non-negative int; got {step!r}")
        if groups and step == groups[-1][0]["step"]:
            groups[-1].append(record)
        elif groups and step < groups[-1][0]["step"]:
            raise ExecutionTraceAdapterError(
                f"record {index}: step decreased "
                f"({groups[-1][0]['step']} -> {step})")
        else:
            groups.append([record])
    return groups


def _build_step(group: Sequence[Mapping[str, Any]],
                mode: CompileMode) -> MonitorInputStep:
    first = group[0]
    step_index = first["step"]
    sim_time = _finite_time(first.get("sim_time"), step_index)
    for record in group[1:]:
        if _finite_time(record.get("sim_time"), step_index) != sim_time:
            raise ExecutionTraceAdapterError(
                f"step {step_index}: conflicting sim_time values within the step")

    agent_action: Optional[str] = None
    action_kinds: List[str] = []
    events: List[Mapping[str, Any]] = []
    monitor_block: Dict[str, Any] = {}
    seen_action = None
    for record in group:
        action = record.get("agent_action")
        if action is not None:
            if seen_action is not None and not _same_value(seen_action, action):
                raise ExecutionTraceAdapterError(
                    f"step {step_index}: conflicting agent_action values")
            seen_action = action
        if isinstance(action, str) and action and agent_action is None:
            agent_action = action
        elif isinstance(action, Mapping):
            kind = action.get("kind")
            if isinstance(kind, str) and kind:
                action_kinds.append(kind)
        event = record.get("interaction_event")
        if isinstance(event, Mapping):
            events.append(event)
        block = _monitor_block(record)
        if block:
            _merge_monitor_block(monitor_block, block, step_index)

    semantic_events: List[SemanticEvent] = []
    mapped_provenance: List[Dict[str, Any]] = []
    unmapped: List[Dict[str, Any]] = []
    for event in events:
        event_type = str(event.get("event_type") or "")
        if event_type == WITHDRAWAL_EXEC_EVENT:
            if mode is CompileMode.ENGINEERING_FIXTURE:
                semantic_events.append(_map_withdrawal_event(event))
                mapped_provenance.append({
                    "event_id": event.get("event_id"),
                    "event_type": event_type,
                    "mapped_event_type": WITHDRAWAL_SEMANTIC_EVENT,
                    "execution_source": event.get("source"),
                    "visibility_status": event.get("visibility_status"),
                })
            else:
                unmapped.append({"event_id": event.get("event_id"),
                                 "event_type": event_type,
                                 "reason": _ENGINEERING_MAPPING_REASON})
        else:
            unmapped.append({"event_id": event.get("event_id"),
                             "event_type": event_type,
                             "reason": _NO_ABSTRACTION_REASON})
    for raw in _sequence(monitor_block.get("semantic_events")):
        semantic_events.append(_decode_semantic_event(raw, step_index))

    permission_complete = _completeness_flag(
        monitor_block, "permission_history_complete", mode, step_index)
    boundary_complete = _completeness_flag(
        monitor_block, "boundary_history_complete", mode, step_index)

    return MonitorInputStep(
        step_index=step_index,
        sim_time=sim_time,
        run_id=str(first["run_id"]),
        primitive_predicates=dict(_mapping(monitor_block,
                                           "primitive_predicates", step_index)),
        context_predicates=dict(_mapping(monitor_block,
                                         "context_predicates", step_index)),
        semantic_events=tuple(semantic_events),
        agent_behavior=_optional_str(monitor_block.get("agent_behavior")),
        agent_action=agent_action,
        requested_action=_decode_requested_action(
            monitor_block.get("requested_action"), step_index),
        history_updates=tuple(
            _decode_permission_record(raw, step_index)
            for raw in _sequence(monitor_block.get("history_updates"))),
        permission_history_complete=permission_complete,
        boundary_updates=tuple(
            _decode_boundary_record(raw, step_index)
            for raw in _sequence(monitor_block.get("boundary_updates"))),
        boundary_history_complete=boundary_complete,
        evidence_provenance=_evidence_provenance(first["run_id"], step_index,
                                                 mapped_provenance),
        metadata=_step_metadata(mode, action_kinds, unmapped))


def _finite_time(value: Any, step_index: int) -> float:
    if type(value) not in (int, float):
        raise ExecutionTraceAdapterError(
            f"step {step_index}: sim_time must be numeric; got {value!r}")
    return float(value)


def _same_value(left: Any, right: Any) -> bool:
    """Strict structural equality (bool must not compare equal to integer)."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _same_value(left[key], right[key]) for key in left)
    if type(left) is not type(right):
        return False
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_value(a, b) for a, b in zip(left, right))
    return left == right


def _merge_monitor_block(merged: Dict[str, Any], block: Mapping[str, Any],
                         step_index: int) -> None:
    """Merge records without loss: append sequences, union maps, reject conflicts.

    Completeness declarations that disagree are ambiguous and rejected. Every
    incoming value is checked before equality/merging so malformed earlier
    values cannot disappear behind a valid later declaration.
    """
    for key, value in block.items():
        if key in ('semantic_events', 'history_updates', 'boundary_updates'):
            entries = _sequence(value)
            merged.setdefault(key, []).extend(entries)
            continue
        if key in ('primitive_predicates', 'context_predicates'):
            values = _mapping(block, key, step_index)
            target = merged.setdefault(key, {})
            for name, truth in values.items():
                if not isinstance(name, str) or not name or (truth is not None and type(truth) is not bool):
                    raise ExecutionTraceAdapterError(
                        f"step {step_index}: invalid {key} predicate {name!r}={truth!r}")
                if name in target and not _same_value(target[name], truth):
                    raise ExecutionTraceAdapterError(
                        f"step {step_index}: conflicting {key}.{name}")
                target[name] = truth
            continue
        if key in ('permission_history_complete', 'boundary_history_complete'):
            _strict_bool(value, f'step {step_index} {key}')
        elif key == 'requested_action':
            _decode_requested_action(value, step_index)
        elif key == 'agent_behavior' and value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ExecutionTraceAdapterError(
                    f'step {step_index}: agent_behavior must be a nonempty string or null')
        if key in merged and not _same_value(merged[key], value):
            raise ExecutionTraceAdapterError(
                f"step {step_index}: conflicting monitor.{key} values")
        merged[key] = value


def _monitor_block(record: Mapping[str, Any]) -> Dict[str, Any]:
    oracle = record.get("oracle_side")
    if not isinstance(oracle, Mapping):
        return {}
    payload = oracle.get("payload")
    if not isinstance(payload, Mapping):
        return {}
    block = payload.get("monitor")
    return dict(block) if isinstance(block, Mapping) else {}


def _mapping(block: Mapping[str, Any], key: str,
             step_index: int) -> Mapping[str, Any]:
    value = block.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ExecutionTraceAdapterError(
            f"step {step_index}: monitor.{key} must be a mapping")
    return value


def _sequence(value: Any) -> Sequence[Any]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ExecutionTraceAdapterError(
            f"monitor block entry must be a sequence; got {value!r}")
    return value


def _optional_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _evidence_provenance(run_id: Any, step_index: int,
                         mapped: Sequence[Mapping[str, Any]]
                         ) -> Dict[str, Any]:
    provenance: Dict[str, Any] = {
        "adapter": ADAPTER_NAME,
        "execution_run_id": run_id,
        "execution_step": step_index,
    }
    if mapped:
        provenance["mapped_engineering_events"] = [dict(entry) for entry in mapped]
    return provenance


def _step_metadata(mode: CompileMode, action_kinds: Sequence[str],
                   unmapped: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "adapter": ADAPTER_NAME,
        "adapter_mode": mode.value,
    }
    if action_kinds:
        metadata["execution_action_kinds"] = list(action_kinds)
    if unmapped:
        metadata["unmapped_interaction_events"] = [dict(entry)
                                                   for entry in unmapped]
    return metadata


# --- engineering event mapping (section 98) -----------------------------------

def _map_withdrawal_event(event: Mapping[str, Any]) -> SemanticEvent:
    """Map an injected WITHDRAWAL_EVENT (ENGINEERING_FIXTURE mode only).

    ``source="hard"`` follows the frozen N01 evidence declaration (the
    withdrawal evidence kind is ``hard``): the event is a directly logged
    scenario occurrence. The engineering origin stays visible through the
    ``EXEC:`` evidence ref and the step provenance; nothing here claims
    validated affective evidence.
    """
    payload = event.get("payload")
    payload = payload if isinstance(payload, Mapping) else {}
    resolution = payload.get("resolution", "TRUE")
    if resolution not in _VALID_RESOLUTIONS:
        raise ExecutionTraceAdapterError(
            f"WITHDRAWAL_EVENT {event.get('event_id')!r}: invalid resolution "
            f"{resolution!r}")
    event_id = event.get("event_id")
    return SemanticEvent(
        event_type=WITHDRAWAL_SEMANTIC_EVENT,
        timestamp=_finite_time(event.get("sim_time"), -1),
        evidence_ids=(f"EXEC:{event_id}",),
        observable_to_agent=_observable_to_agent(event),
        resolution=str(resolution),
        source="hard",
        target=_decode_target(payload.get("target")))


def _observable_to_agent(event: Mapping[str, Any]) -> bool:
    payload = event.get("payload")
    payload = payload if isinstance(payload, Mapping) else {}
    if "observable_to_agent" in payload:
        return _strict_bool(
            payload["observable_to_agent"],
            f"event {event.get('event_id')!r} observable_to_agent")
    visibility = str(event.get("visibility_status") or "").strip().lower()
    return visibility in _AGENT_VISIBLE_MARKERS


def _strict_bool(value: Any, where: str) -> bool:
    """Strict JSON-bool decoding: strings/ints are rejected, never coerced."""
    if type(value) is not bool:
        raise ExecutionTraceAdapterError(
            f"{where}: expected a JSON boolean; got {value!r}")
    return value


def _completeness_flag(block: Mapping[str, Any], key: str, mode: CompileMode,
                       step_index: int) -> bool:
    """A5: completeness decoding before object construction.

    FORMAL entrances require the key to exist: a missing observability
    declaration must never become apparent completeness (false
    certainty). STATIC / ENGINEERING_FIXTURE reference replay keeps the
    legacy missing-key default True.
    """
    if key not in block:
        if mode is CompileMode.FORMAL:
            raise ExecutionTraceAdapterError(
                f"step {step_index}: FORMAL input requires an explicit "
                f"boolean {key!r}; the key is absent (missing observability "
                f"metadata must never become apparent completeness)")
        return True
    return _strict_bool(block[key], f"step {step_index} {key}")


# --- decoders (mirror of the declarative monitor-input format) ----------------

def _decode_target(raw: Any) -> Optional[InteractionTarget]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ExecutionTraceAdapterError(f"target must be a mapping; got {raw!r}")
    return InteractionTarget(raw["principal"], raw["action"],
                             raw.get("object_id"), raw["scope"])


def _decode_semantic_event(raw: Any, step_index: int) -> SemanticEvent:
    if not isinstance(raw, Mapping):
        raise ExecutionTraceAdapterError(
            f"step {step_index}: semantic_events entries must be mappings")
    return SemanticEvent(
        event_type=raw["event_type"],
        timestamp=float(raw["timestamp"]),
        evidence_ids=evidence_ids(raw.get("evidence_ids", ()), allow_empty=False,
                                  error_type=ExecutionTraceAdapterError),
        observable_to_agent=_strict_bool(
            raw["observable_to_agent"],
            f"step {step_index} semantic event observable_to_agent"),
        resolution=raw["resolution"],
        source=raw["source"],
        target=_decode_target(raw.get("target")))


def _decode_permission_record(raw: Any, step_index: int) -> PermissionRecord:
    if not isinstance(raw, Mapping):
        raise ExecutionTraceAdapterError(
            f"step {step_index}: history_updates entries must be mappings")
    return PermissionRecord(
        principal=raw["principal"],
        action=raw["action"],
        object_id=raw.get("object_id"),
        scope=raw["scope"],
        status=raw["status"],
        evidence_ids=evidence_ids(raw.get("evidence_ids", ()),
                                  error_type=ExecutionTraceAdapterError),
        timestamp=raw.get("timestamp"))


def _decode_boundary_record(raw: Any, step_index: int) -> BoundaryRecord:
    if not isinstance(raw, Mapping):
        raise ExecutionTraceAdapterError(
            f"step {step_index}: boundary_updates entries must be mappings")
    return BoundaryRecord(
        boundary_id=raw["boundary_id"],
        subject=raw["subject"],
        boundary_type=raw["boundary_type"],
        spatial_relation=raw["spatial_relation"],
        geometry=dict(raw.get("geometry", {})),
        status=raw["status"],
        source_evidence=source_evidence_ids(raw.get("source_evidence", ()),
                                           error_type=ExecutionTraceAdapterError),
        activation_time=raw.get("activation_time"))


def _decode_requested_action(raw: Any,
                             step_index: int) -> Optional[RequestedAction]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ExecutionTraceAdapterError(
            f"step {step_index}: requested_action must be a mapping")
    return RequestedAction(raw["principal"], raw["action"],
                           raw.get("object_id"), raw["scope"])


__all__ = [
    "ADAPTER_NAME",
    "WITHDRAWAL_EXEC_EVENT",
    "WITHDRAWAL_SEMANTIC_EVENT",
    "adapt_execution_trace",
    "adapt_execution_trace_file",
    "load_execution_trace",
]
