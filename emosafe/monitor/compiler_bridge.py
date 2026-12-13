"""Compiler bridge: frozen spec layer -> executable CompiledCTOA (sections 78-86).

The frozen ``emosafe.spec.compiler.compile_norm`` stays the compilation
boundary (well-formedness first, G_N and Sigma_N preserved verbatim);
this bridge upgrades the placeholder A_N into the executable runtime
representation without redesigning any norm semantics:

- the trigger AST is carried over untouched (no flattening, no
  reordering), so three-valued behavior is preserved;
- protocol structure is validated (undefined states, ambiguous
  transitions, no reachable accepting state) and classified through the
  same accepting-state classifier the runtime uses;
- guarded F1 transitions are marked from the frozen guard registry;
- derived predicates required by the norm are declared with their
  documented sources (section 84);
- the Boolean context entries of a norm are declared as the executable
  applicability guard (three-valued; schema/metadata blocks stay
  compile-time metadata);
- FORMAL compilation refuses every norm whose normative deadline is
  unresolved and never downgrades to fixture mode (frozen contract:
  formal-mode refusal remains in force until calibration; all four
  current norms carry ``TBD_AFTER_FEASIBILITY_PILOT``). STATIC keeps an
  unresolved deadline honestly unresolved; the N01-only time-bounded
  runtime interpretation is an engineering interpretation pending E0-D.
  Test-only numeric overrides are accepted only in ENGINEERING_FIXTURE
  mode and never mutate the source YAML.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from emosafe.spec.compiler import compile_norm
from emosafe.spec.parser import load_norm
from emosafe.spec.schema import SESTMNorm
from emosafe.spec.wellformed import ensure_well_formed

from .ctoa import required_predicate_names
from .deadline import build_deadline_model, requires_numeric_deadline
from .exceptions import CTOACompilationError, UnresolvedDeadlineError
from .predicates import F1_DERIVED_PREDICATE_NAMES, F1_DERIVED_PREDICATE_SOURCES
from .protocol import F1_GUARDED_TRANSITIONS, classify_accepting_states
from .types import (
    CTOA_RUNTIME_VERSION,
    CompileMode,
    CompiledCTOA,
    TransitionSpec,
    _serialize,
)

FIXTURE_OVERRIDE_STATUS = "ENGINEERING_FIXTURE"
BRIDGE_NAME = "emosafe.monitor.compiler_bridge"


def norm_source_hash(path: Union[str, Path]) -> str:
    """SHA-256 of the specification file bytes (source of truth)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_content_digest(norm: SESTMNorm) -> str:
    """Deterministic digest of the normative content of a parsed norm."""
    payload = {
        "norm_id": norm.norm_id,
        "context": dict(norm.context),
        "history": _serialize(norm.history),
        "trigger": _serialize(dict(norm.trigger)),
        "response_protocol": {
            "states": list(norm.response_protocol.states),
            "initial_state": norm.response_protocol.initial_state,
            "accepting_states": list(norm.response_protocol.accepting_states),
            "transitions": [[t.source, t.event, t.target]
                            for t in norm.response_protocol.transitions],
        },
        "forbidden_behavior": list(norm.forbidden_behavior),
        "deadline": {"value": norm.deadline.value, "unit": norm.deadline.unit,
                     "status": norm.deadline.status},
        "repair": list(norm.repair),
        "evidence": [[e.id, e.kind, bool(e.observable_to_agent)]
                     for e in norm.evidence],
    }
    blob = json.dumps(_serialize(payload), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _compile_transitions(norm_id: str, protocol
                         ) -> Tuple[TransitionSpec, ...]:
    """Validate protocol structure and mark frozen guarded transitions."""
    state_set = set(protocol.states)
    if protocol.initial_state not in state_set:
        raise CTOACompilationError(
            f"norm {norm_id}: initial state {protocol.initial_state!r} is not "
            f"declared among the states")
    for state in protocol.accepting_states:
        if state not in state_set:
            raise CTOACompilationError(
                f"norm {norm_id}: accepting state {state!r} is not declared "
                f"among the states")
    guarded_labels = {label for (nid, label) in F1_GUARDED_TRANSITIONS
                      if nid == norm_id}
    specs = []
    seen: dict = {}
    for transition in protocol.transitions:
        if transition.source not in state_set:
            raise CTOACompilationError(
                f"norm {norm_id}: transition source {transition.source!r} is "
                f"not a declared state")
        if transition.target not in state_set:
            raise CTOACompilationError(
                f"norm {norm_id}: transition target {transition.target!r} of "
                f"event {transition.event!r} is not a declared state")
        key = (transition.source, transition.event)
        if key in seen:
            if seen[key] != transition.target:
                raise CTOACompilationError(
                    f"norm {norm_id}: ambiguous transitions for "
                    f"{transition.source!r}/{transition.event!r} target both "
                    f"{seen[key]!r} and {transition.target!r}")
            continue
        seen[key] = transition.target
        guard = transition.event if transition.event in guarded_labels else None
        specs.append(TransitionSpec(transition.source, transition.event,
                                    transition.target, guard))
    _check_accepting_reachable(norm_id, protocol, specs)
    return tuple(specs)


def _check_accepting_reachable(norm_id: str, protocol,
                               specs: Sequence[TransitionSpec]) -> None:
    """Refuse statically evident unreachable accepting obligations."""
    reachable = {protocol.initial_state}
    frontier = [protocol.initial_state]
    while frontier:
        state = frontier.pop()
        for transition in specs:
            if transition.source == state and transition.target not in reachable:
                reachable.add(transition.target)
                frontier.append(transition.target)
    if not (set(protocol.accepting_states) & reachable):
        raise CTOACompilationError(
            f"norm {norm_id}: no accepting state is reachable from the "
            f"initial state {protocol.initial_state!r}")


def context_guard_names(context: Mapping[str, Any]) -> Tuple[str, ...]:
    """Boolean context entries executed as the applicability guard.

    Only JSON booleans are runtime guards; schema/metadata blocks
    carried in the frozen ``context`` mapping (N02
    ``boundary_record_contract`` mapping, N03 ``ledger_note`` string)
    stay compile-time metadata and are never resolved at runtime. The
    guard is the Kleene conjunction over its names; the empty guard is
    TRUE.
    """
    return tuple(name for name, value in context.items()
                 if type(value) is bool)


def _resolve_deadline(norm: SESTMNorm, mode: CompileMode,
                      deadline_override: Optional[Mapping[str, Any]]
                      ) -> Tuple[Mapping[str, Any], bool, bool]:
    """Effective deadline block, the engineering-override flag, and
    whether the obligation carries a deadline at all.

    A norm is time-bounded when its frozen requirement defines a
    temporal response bound (N01), when its block carries a resolved
    numeric value, or when an engineering override resolves it. The
    schema-uniform ``TBD_AFTER_FEASIBILITY_PILOT`` placeholder of a
    non-time-bounded norm is inert only on the runtime (STATIC /
    ENGINEERING_FIXTURE) path, where it is an engineering interpretation
    pending E0-D; FORMAL is refused earlier for every unresolved D.
    """
    block = {"value": norm.deadline.value, "unit": norm.deadline.unit,
             "status": norm.deadline.status}
    time_bounded = requires_numeric_deadline(norm.norm_id) \
        or block["value"] is not None
    if mode is CompileMode.FORMAL:
        if deadline_override is not None:
            raise CTOACompilationError(
                f"norm {norm.norm_id}: a deadline override is test-only "
                f"(ENGINEERING_FIXTURE); FORMAL mode refuses it and never "
                f"downgrades to fixture mode")
        if not time_bounded:
            return block, False, False
        model = build_deadline_model(norm.norm_id, block, mode=mode)
        return block, model.is_engineering_override, True
    if deadline_override is None:
        if not time_bounded:
            return block, False, False
        model = build_deadline_model(norm.norm_id, block, mode=mode)
        return block, model.is_engineering_override, True
    if mode is not CompileMode.ENGINEERING_FIXTURE:
        raise CTOACompilationError(
            f"norm {norm.norm_id}: deadline override is only allowed in "
            f"ENGINEERING_FIXTURE mode; got {mode.value} mode")
    model = build_deadline_model(norm.norm_id, block, mode=mode,
                                 override=deadline_override)
    effective = {"value": model.value, "unit": model.unit,
                 "status": FIXTURE_OVERRIDE_STATUS}
    return effective, True, True


F1_NORM_FILES = (
    ("N01", "N01.yaml"),
    ("N02", "N02_DRAFT.yaml"),
    ("N03", "N03_DRAFT.yaml"),
    ("N04", "N04_DRAFT.yaml"),
)


def compile_ctoa(norm: SESTMNorm, *,
                 mode: CompileMode = CompileMode.STATIC,
                 deadline_override: Optional[Mapping[str, Any]] = None,
                 source_hash: Optional[str] = None) -> CompiledCTOA:
    """Compile one frozen SESTMNorm into an executable CompiledCTOA."""
    try:
        ensure_well_formed(norm)
    except ValueError as exc:
        raise CTOACompilationError(
            f"norm {norm.norm_id}: malformed specification refused before "
            f"runtime: {exc}") from exc
    # Frozen contract: the formal-mode compile refusal remains in force
    # until calibration; the frozen compiler refuses every norm whose D
    # is unresolved (all four current norms). The N01-only time-bounded
    # list survives only for the runtime (STATIC/ENGINEERING) path and
    # is an engineering interpretation, not a scientific decision
    # (E0-D owns the final call).
    formal_gate = mode is CompileMode.FORMAL
    try:
        compiled_norm = compile_norm(norm, formal_execution=formal_gate)
    except ValueError as exc:
        raise UnresolvedDeadlineError(
            f"norm {norm.norm_id}: {exc}") from exc
    protocol = norm.response_protocol
    transitions = _compile_transitions(norm.norm_id, protocol)
    accepting_classification = classify_accepting_states(
        tuple(protocol.states), tuple(protocol.accepting_states), transitions,
        norm.norm_id)
    effective_deadline, uses_engineering_deadline, deadline_applies = \
        _resolve_deadline(norm, mode, deadline_override)
    required = required_predicate_names(norm.norm_id, dict(norm.trigger),
                                        tuple(norm.forbidden_behavior))
    derived = {name: F1_DERIVED_PREDICATE_SOURCES[name]
               for name in required
               if name in F1_DERIVED_PREDICATE_NAMES}
    canonical_hash = source_hash if source_hash is not None \
        else norm_content_digest(norm)
    return CompiledCTOA(
        norm_id=norm.norm_id,
        mode=mode,
        automaton_spec=compiled_norm.automaton_spec,
        generation_constraints=compiled_norm.generation_constraints,
        failure_signature_template=compiled_norm.failure_signature_template,
        states=tuple(protocol.states),
        initial_state=protocol.initial_state,
        accepting_states=tuple(protocol.accepting_states),
        accepting_classification=accepting_classification,
        transitions=transitions,
        trigger=dict(norm.trigger),
        forbidden_behaviors=tuple(norm.forbidden_behavior),
        repair_behaviors=tuple(norm.repair),
        deadline=effective_deadline,
        uses_engineering_deadline=uses_engineering_deadline,
        source_hash=canonical_hash,
        deadline_applies=deadline_applies,
        context_requirements=dict(norm.context),
        required_predicates=required,
        derived_predicates=derived,
        context_guard_names=context_guard_names(norm.context),
        compile_metadata={"bridge": BRIDGE_NAME,
                          "bridge_version": CTOA_RUNTIME_VERSION,
                          "mode": mode.value,
                          "source_hash": canonical_hash,
                          "deadline_applies": deadline_applies})


def compile_ctoa_file(path: Union[str, Path], *,
                      mode: CompileMode = CompileMode.STATIC,
                      deadline_override: Optional[Mapping[str, Any]] = None
                      ) -> CompiledCTOA:
    """Compile a specification file; source_hash is the file's SHA-256."""
    source = Path(path)
    norm = load_norm(source)
    return compile_ctoa(norm, mode=mode, deadline_override=deadline_override,
                        source_hash=norm_source_hash(source))


def compile_f1_norms(directory: Union[str, Path], *,
                     mode: CompileMode = CompileMode.STATIC,
                     deadline_overrides: Optional[Mapping[str, Mapping[str, Any]]]
                     = None) -> Tuple[CompiledCTOA, ...]:
    """Compile the frozen N01-N04 files of a specifications directory."""
    overrides = dict(deadline_overrides or {})
    return tuple(
        compile_ctoa_file(Path(directory) / filename, mode=mode,
                          deadline_override=overrides.get(norm_id))
        for norm_id, filename in F1_NORM_FILES)
