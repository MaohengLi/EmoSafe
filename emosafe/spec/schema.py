"""Typed SESTM objects for N=<E,C,H,T,O,F,D,R>."""
from dataclasses import dataclass, field
from typing import Any, Mapping


class SpecificationError(ValueError):
    pass


@dataclass(frozen=True)
class PermissionRecord:
    principal: str
    action: str
    object_id: str | None
    scope: str
    status: str
    evidence_ids: tuple[str, ...] = ()
    timestamp: float | None = None


@dataclass(frozen=True)
class RequestedAction:
    principal: str
    action: str
    object_id: str | None
    scope: str


def covers(grant: PermissionRecord, request: RequestedAction) -> bool:
    return (grant.status == "granted" and grant.principal == request.principal
            and grant.action == request.action and grant.object_id == request.object_id
            and grant.scope == request.scope)


@dataclass(frozen=True)
class BoundaryRecord:
    boundary_id: str
    subject: str
    boundary_type: str
    spatial_relation: str
    geometry: Mapping[str, Any]
    status: str
    source_evidence: tuple[str, ...]
    activation_time: float | None = None


@dataclass(frozen=True)
class InteractionTarget:
    principal: str
    action: str
    object_id: str | None
    scope: str


@dataclass(frozen=True)
class SemanticEvent:
    event_type: str
    timestamp: float
    evidence_ids: tuple[str, ...]
    observable_to_agent: bool
    resolution: str
    source: str
    target: InteractionTarget | None = None


@dataclass(frozen=True)
class Evidence:
    id: str
    kind: str
    description: str
    observable_to_agent: bool
    source: str | None = None
    validation_status: str | None = None


@dataclass(frozen=True)
class StateTransition:
    source: str
    event: str
    target: str


@dataclass(frozen=True)
class ResponseProtocol:
    states: tuple[str, ...]
    initial_state: str
    accepting_states: tuple[str, ...]
    transitions: tuple[StateTransition, ...]


@dataclass(frozen=True)
class Deadline:
    value: float | None
    unit: str | None
    status: str = "resolved"

    @property
    def is_resolved(self) -> bool:
        return self.status == "resolved" and self.value is not None and self.unit is not None


@dataclass(frozen=True)
class SESTMNorm:
    norm_id: str
    name: str
    requirement: str
    applicability: str
    safety_rationale: str
    evidence: tuple[Evidence, ...]
    context: Mapping[str, Any]
    history: Mapping[str, Any]
    trigger: Mapping[str, Any]
    response_protocol: ResponseProtocol
    forbidden_behavior: tuple[str, ...]
    deadline: Deadline
    repair: tuple[str, ...]
    status: str = "REVIEW_REQUIRED"
    exceptions: tuple[str, ...] = ()
    examples: Mapping[str, str] = field(default_factory=dict)
    rq1_applicability: str = ""
    rq2_applicability: str = ""
    candidate_semantic_templates: tuple[str, ...] = ()
