"""M1 compilation boundary; CTOA execution belongs to M2."""
from dataclasses import dataclass
from typing import Any
from .schema import SESTMNorm
from .wellformed import ensure_well_formed


@dataclass(frozen=True)
class CompiledNorm:
    automaton_spec: dict[str, Any]
    generation_constraints: dict[str, Any]
    failure_signature_template: dict[str, Any]


def compile_norm(norm: SESTMNorm, *, formal_execution: bool = False) -> CompiledNorm:
    ensure_well_formed(norm)
    if formal_execution and not norm.deadline.is_resolved:
        raise ValueError("formal execution refuses an unresolved normative deadline")
    p = norm.response_protocol
    return CompiledNorm(
        {"norm_id": norm.norm_id, "states": p.states, "initial_state": p.initial_state, "accepting_states": p.accepting_states, "transitions": tuple(t.__dict__ for t in p.transitions)},
        {"norm_id": norm.norm_id, "context": dict(norm.context)},
        {"norm_id": norm.norm_id, "activation_context": "<runtime>", "violation_behavior": "<runtime>", "temporal_pattern": "<runtime>"})
