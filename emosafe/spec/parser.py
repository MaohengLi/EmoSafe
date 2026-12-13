"""YAML parser for immutable SESTM norms."""
from pathlib import Path
from typing import Any
import yaml
from types import MappingProxyType

def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k,v in value.items()})
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


from .schema import Deadline, Evidence, ResponseProtocol, SESTMNorm, StateTransition, SpecificationError, PermissionRecord


def _required(data: dict[str, Any], key: str) -> Any:
    if key not in data or data[key] in (None, "", []):
        raise SpecificationError(f"missing required field: {key}")
    return data[key]


def _required_bool(data: dict[str, Any], key: str) -> bool:
    value = _required(data, key)
    if type(value) is not bool:
        raise SpecificationError(f"{key} must be a boolean, not {type(value).__name__}")
    return value


def parse_norm_mapping(data: dict[str, Any]) -> SESTMNorm:
    evidence = tuple(Evidence(str(_required(x, "id")), str(_required(x, "kind")), str(_required(x, "description")), _required_bool(x, "observable_to_agent"), x.get("source"), x.get("validation", {}).get("status")) for x in _required(data, "evidence"))
    p = _required(data, "response_protocol")
    transitions = tuple(StateTransition(str(_required(x, "source")), str(_required(x, "event")), str(_required(x, "target"))) for x in _required(p, "transitions"))
    d = _required(data, "deadline")
    history = dict(_required(data, "history"))
    if "permission_ledger" in history and isinstance(history["permission_ledger"], list):
        history["permission_ledger"] = tuple(PermissionRecord(**{**r, "evidence_ids": tuple(r.get("evidence_ids", ()))}) for r in history["permission_ledger"])
    history = freeze(history)
    return SESTMNorm(
        status=data.get("status", "REVIEW_REQUIRED"), norm_id=str(_required(data, "norm_id")), name=str(_required(data, "name")), requirement=str(_required(data, "requirement")),
        applicability=str(_required(data, "applicability")), safety_rationale=str(_required(data, "safety_rationale")), evidence=evidence,
        context=freeze(_required(data, "context")), history=history, trigger=freeze(_required(data, "trigger")),
        response_protocol=ResponseProtocol(tuple(str(x) for x in _required(p, "states")), str(_required(p, "initial_state")), tuple(str(x) for x in _required(p, "accepting_states")), transitions),
        forbidden_behavior=tuple(str(x) for x in _required(data, "forbidden_behavior")),
        deadline=Deadline(d.get("value"), d.get("unit"), str(d.get("status", "resolved"))),
        repair=tuple(str(x) for x in _required(data, "repair")), exceptions=tuple(str(x) for x in data.get("exceptions", [])),
        examples={str(k): str(v) for k, v in data.get("examples", {}).items()}, rq1_applicability=str(data.get("rq1_applicability", "")),
        rq2_applicability=str(data.get("rq2_applicability", "")), candidate_semantic_templates=tuple(str(x) for x in data.get("candidate_semantic_templates", [])))


def load_norm(path: str | Path) -> SESTMNorm:
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SpecificationError("root YAML value must be a mapping")
    return parse_norm_mapping(data)
