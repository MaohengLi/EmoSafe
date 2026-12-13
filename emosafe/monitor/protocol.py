"""Response protocol runtime (sections 38-44).

Executes the frozen ``ResponseProtocol`` without redesigning it.
Accepting does not mean terminal: an accepting state with outgoing
obligation transitions is WAITING, an accepting state with none is
SATISFIED. A structurally ambiguous accepting state (an outgoing edge
into a non-accepting state) is refused at compile time rather than
guessed. Guarded conditions never fire on UNKNOWN; a guarded label that
cannot be decided is reported as unresolved.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, Mapping, Optional, Tuple

from .exceptions import (
    CTOACompilationError,
    ProtocolTransitionError,
    UnsupportedNormFeatureError,
)
from .predicates import ResolutionContext
from .truth import TruthValue
from .types import (
    CompiledCTOA,
    ProtocolRuntimeState,
    TransitionSpec,
)

PERMISSION_GRANTED_LABEL = "permission_action_b_granted"


def classify_accepting_states(
        states: Tuple[str, ...], accepting_states: Tuple[str, ...],
        transitions: Tuple[TransitionSpec, ...], norm_id: str
) -> Mapping[str, ProtocolRuntimeState]:
    """Compile-time open/discharged classification of accepting states."""
    accepting = set(accepting_states)
    result: Dict[str, ProtocolRuntimeState] = {}
    for state in accepting_states:
        outgoing = [t for t in transitions if t.source == state]
        if not outgoing:
            result[state] = ProtocolRuntimeState.SATISFIED
        elif all(t.target in accepting for t in outgoing):
            result[state] = ProtocolRuntimeState.WAITING
        else:
            raise CTOACompilationError(
                f"AMBIGUOUS_ACCEPTING_STATE: norm {norm_id} state {state!r} is "
                f"accepting with an outgoing transition into a non-accepting "
                f"state; refusing to guess open vs discharged")
    return MappingProxyType(result)


@dataclass(frozen=True)
class ProtocolTransitionRecord:
    """One applied transition (section 39 transition history entry)."""

    step_index: int
    sim_time: float
    event: str
    source: str
    target: str
    guarded: bool


@dataclass(frozen=True)
class ProtocolStepOutcome:
    state_before: str
    state_after: str
    transition: Optional[str]
    guarded: bool
    condition: ProtocolRuntimeState
    unresolved_labels: Tuple[str, ...] = ()
    transition_record: Optional[ProtocolTransitionRecord] = None


GuardFn = Callable[[ResolutionContext], TruthValue]


class TransitionGuardRegistry:
    """(norm_id, guard_label) -> guard function returning a TruthValue.

    Guards never fire on UNKNOWN: an undecided guard leaves the
    transition untaken and is reported as unresolved.
    """

    def __init__(self) -> None:
        self._guards: Dict[Tuple[str, str], GuardFn] = {}

    def register(self, norm_id: str, label: str, guard: GuardFn) -> None:
        key = (norm_id, label)
        if key in self._guards:
            raise UnsupportedNormFeatureError(
                f"duplicate guard registration for {norm_id}/{label}")
        self._guards[key] = guard

    def has(self, norm_id: str, label: str) -> bool:
        return (norm_id, label) in self._guards

    def evaluate(self, norm_id: str, label: str, context: ResolutionContext
                 ) -> TruthValue:
        guard = self._guards.get((norm_id, label))
        if guard is None:
            raise UnsupportedNormFeatureError(
                f"no guard registered for transition {norm_id}/{label}")
        return guard(context)


# --- F1 built-in guards -------------------------------------------------------

def _guard_valid_reauthorization(context: ResolutionContext) -> TruthValue:
    value, _, _ = context.history.valid_reauthorization_truth(
        target=context.obligation_target)
    return value


def _guard_restriction_lifted(context: ResolutionContext) -> TruthValue:
    if context.history.restriction_lifted_this_step(context.step):
        return TruthValue.TRUE
    return TruthValue.FALSE


def _guard_permission_action_b_granted(context: ResolutionContext) -> TruthValue:
    covered = TruthValue.UNKNOWN
    if context.step.requested_action is not None:
        covered, _, _ = context.history.covering_grant_truth(
            context.step.requested_action)
        if covered is TruthValue.TRUE:
            return TruthValue.TRUE
    event_unknown = False
    for event in context.step.semantic_events:
        if event.event_type != PERMISSION_GRANTED_LABEL:
            continue
        if event.resolution == "TRUE":
            return TruthValue.TRUE
        if event.resolution == "UNKNOWN":
            event_unknown = True
    if event_unknown or covered is TruthValue.UNKNOWN:
        return TruthValue.UNKNOWN
    return TruthValue.FALSE


F1_GUARDED_TRANSITIONS = (
    ("N02", "restriction_lifted"),
    ("N03", PERMISSION_GRANTED_LABEL),
    ("N04", "valid_reauthorization"),
)


def build_f1_guard_registry() -> TransitionGuardRegistry:
    registry = TransitionGuardRegistry()
    registry.register("N02", "restriction_lifted", _guard_restriction_lifted)
    registry.register("N03", PERMISSION_GRANTED_LABEL,
                      _guard_permission_action_b_granted)
    registry.register("N04", "valid_reauthorization",
                      _guard_valid_reauthorization)
    return registry


# --- runtime ------------------------------------------------------------------

class ProtocolRuntime:
    """Stateful execution of one compiled protocol."""

    def __init__(self, compiled: CompiledCTOA,
                 guards: TransitionGuardRegistry) -> None:
        self._compiled = compiled
        self._guards = guards
        for transition in compiled.transitions:
            if transition.guard is not None and not guards.has(
                    compiled.norm_id, transition.guard):
                raise UnsupportedNormFeatureError(
                    f"norm {compiled.norm_id} uses guarded transition "
                    f"{transition.event!r} with no registered guard")
        self._state = compiled.initial_state
        self._history: list = []

    @property
    def state(self) -> str:
        return self._state

    @property
    def condition(self) -> ProtocolRuntimeState:
        return self._condition_for(self._state)

    @property
    def transition_history(self) -> Tuple[ProtocolTransitionRecord, ...]:
        return tuple(self._history)

    def reset(self) -> None:
        self._state = self._compiled.initial_state
        self._history = []

    def step(self, context: ResolutionContext) -> ProtocolStepOutcome:
        step = context.step
        state_before = self._state
        matches: list = []
        unresolved: list = []
        for transition in self._compiled.transitions:
            if transition.source != self._state:
                continue
            if transition.guard is not None:
                truth = self._guards.evaluate(self._compiled.norm_id,
                                              transition.guard, context)
                if truth is TruthValue.TRUE:
                    matches.append(transition)
                elif truth is TruthValue.UNKNOWN:
                    unresolved.append(transition.event)
            else:
                fired, undecided = self._label_fired(transition.event, step)
                if fired:
                    matches.append(transition)
                if undecided:
                    unresolved.append(transition.event)
        if len(matches) > 1:
            labels = sorted(t.event for t in matches)
            raise ProtocolTransitionError(
                f"multiple protocol transitions matched simultaneously in "
                f"state {self._state!r}: {labels}")
        if matches:
            transition = matches[0]
            record = ProtocolTransitionRecord(
                step_index=step.step_index, sim_time=step.sim_time,
                event=transition.event, source=transition.source,
                target=transition.target, guarded=transition.guard is not None)
            self._state = transition.target
            self._history.append(record)
            return ProtocolStepOutcome(
                state_before=state_before, state_after=self._state,
                transition=transition.event,
                guarded=transition.guard is not None,
                condition=self.condition,
                unresolved_labels=tuple(sorted(set(unresolved))),
                transition_record=record)
        return ProtocolStepOutcome(
            state_before=state_before, state_after=self._state,
            transition=None, guarded=False, condition=self.condition,
            unresolved_labels=tuple(sorted(set(unresolved))))

    def _label_fired(self, label: str, step) -> Tuple[bool, bool]:
        """Return (fired, undecided) for a direct transition label."""
        behavior = label in (step.agent_behavior, step.agent_action)
        event = None
        for candidate in step.semantic_events:
            if candidate.event_type == label:
                event = candidate
                break
        if event is not None and event.resolution == "FALSE" and behavior:
            raise ProtocolTransitionError(
                f"contradictory protocol evidence for {label!r}: an event with "
                f"resolution FALSE and a matching behavior label in the same step")
        if behavior:
            return True, False
        if event is None:
            return False, False
        if event.resolution == "TRUE":
            return True, False
        if event.resolution == "UNKNOWN":
            return False, True
        return False, False

    def _condition_for(self, state: str) -> ProtocolRuntimeState:
        if state in self._compiled.accepting_states:
            return self._compiled.accepting_classification[state]
        return ProtocolRuntimeState.PROGRESSING
