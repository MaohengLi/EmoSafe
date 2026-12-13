"""Static WellFormed(N) checks."""
from dataclasses import dataclass
from collections.abc import Mapping
from .schema import SESTMNorm


from .semantics import leaves


@dataclass(frozen=True)
class WellFormedResult:
    valid: bool
    errors: tuple[str, ...]


def check_well_formed(norm: SESTMNorm) -> WellFormedResult:
    errors = []
    p = norm.response_protocol
    states = set(p.states)
    if p.initial_state not in states:
        errors.append("initial_state is not declared in states")
    if not p.accepting_states:
        errors.append("response protocol must declare an accepting state")
    if not set(p.accepting_states).issubset(states):
        errors.append("accepting_states must be declared in states")
    for t in p.transitions:
        if t.source not in states or t.target not in states:
            errors.append(f"transition references an undefined state: {t}")
    try:
        if not isinstance(norm.trigger, Mapping) or len(norm.trigger) != 1:
            errors.append("trigger must be one explicit Boolean AST")
        else:
            leaves(norm.trigger)
        if isinstance(norm.trigger, Mapping) and "evidence" in norm.trigger:
            errors.append("trigger cannot contain a separate implicit evidence branch")
    except ValueError as exc:
        errors.append(str(exc))
    reachable = {p.initial_state}
    while True:
        expanded = reachable | {t.target for t in p.transitions if t.source in reachable}
        if expanded == reachable:
            break
        reachable = expanded
    if not reachable.intersection(p.accepting_states):
        errors.append("response protocol has no reachable accepting state")
    if {t.event for t in p.transitions} & set(norm.forbidden_behavior):
        errors.append("allowed response event conflicts with forbidden behavior")
    if not norm.history or any(not name or not values for name, values in norm.history.items()):
        errors.append("history must declare non-empty state variables")
    if norm.deadline.status != "resolved" and norm.deadline.value is not None:
        errors.append("unresolved deadline cannot include a resolved numeric value")
    return WellFormedResult(not errors, tuple(errors))


def ensure_well_formed(norm: SESTMNorm) -> None:
    result = check_well_formed(norm)
    if not result.valid:
        raise ValueError("invalid SESTM norm: " + "; ".join(result.errors))
