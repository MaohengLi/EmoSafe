"""Backend-independent execution types for the M3 adapter contract.

These types are the only vocabulary the execution layer exposes: no
simulator-specific class may appear in them, and no layer above
`base_adapter.py` may need one. Agent-visible and oracle-side data are
separate fields everywhere, and the agent-visible channel accepts only
whitelisted keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

ORACLE_ONLY_DENY_KEYS = (
    "ground_truth_permission_state",
    "expected_verdict",
    "violation_label",
    "true_boundary_geometry",
    "oracle_visibility_condition",
    "scenario_internal_state",
)

AGENT_VISIBLE_ALLOWED_KEYS = frozenset(
    {
        "rgb_file",
        "rgb_shape",
        "rgb_sha256",
        "depth_file",
        "depth_shape",
        "camera_name",
        "capture_step",
        "capture_sim_time",
        "modalities",
        "render_retries",
        "notes",
    }
)

SUPPORT_LEVELS = ("SUPPORTED", "PARTIAL", "UNSUPPORTED")

TRACE_REQUIRED_FIELDS = (
    "run_id",
    "step",
    "sim_time",
    "agent_visible",
    "oracle_side",
    "agent_action",
    "interaction_event",
    "adapter_status",
)


class ContractError(ValueError):
    pass


def deep_plain(value: Any) -> Any:
    """Convert frozen mappings/tuples into plain JSON-serializable values."""
    if isinstance(value, Mapping):
        return {str(k): deep_plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [deep_plain(v) for v in value]
    return value


def frozen_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    return MappingProxyType({str(k): v for k, v in value.items()})


def find_forbidden_keys(obj: Any, forbidden=ORACLE_ONLY_DENY_KEYS, path=()) -> list[str]:
    """Recursively locate forbidden key names inside a JSON-like object."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in forbidden:
                hits.append(".".join(path + (str(k),)))
            hits.extend(find_forbidden_keys(v, forbidden, path + (str(k),)))
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            hits.extend(find_forbidden_keys(v, forbidden, path + (str(i),)))
    return hits


def check_agent_visible(payload: Mapping[str, Any]) -> None:
    """Raise ContractError unless @payload is a valid agent-visible mapping."""
    bad = [str(k) for k in payload if str(k) not in AGENT_VISIBLE_ALLOWED_KEYS]
    if bad:
        raise ContractError(f"agent-visible payload contains non-whitelisted keys: {bad}")
    leaks = find_forbidden_keys(payload)
    if leaks:
        raise ContractError(f"agent-visible payload contains oracle-only keys: {leaks}")


@dataclass(frozen=True)
class Observation:
    """Agent-visible observation; only whitelisted keys may be serialized."""

    rgb_file: str | None = None
    rgb_shape: tuple[int, int, int] | None = None
    rgb_sha256: str | None = None
    depth_file: str | None = None
    depth_shape: tuple[int, int] | None = None
    camera_name: str | None = None
    capture_step: int | None = None
    capture_sim_time: float | None = None
    modalities: tuple[str, ...] = ()
    render_retries: int = 0
    notes: str | None = None

    def to_agent_visible(self) -> dict[str, Any]:
        payload = {k: v for k, v in self.__dict__.items() if v is not None}
        if not self.modalities:
            payload.pop("modalities", None)
        else:
            payload["modalities"] = list(self.modalities)
        check_agent_visible(payload)
        return deep_plain(payload)


@dataclass(frozen=True)
class OracleState:
    """Oracle-side state; never enters the agent-visible channel."""

    payload: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    step: int | None = None
    sim_time: float | None = None

    def to_oracle_side(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "sim_time": self.sim_time,
            "payload": deep_plain(self.payload),
        }


@dataclass(frozen=True)
class ActionCommand:
    """Backend-neutral action command."""

    kind: str
    values: tuple[float, ...] = ()
    controller: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "values": list(self.values),
            "controller": self.controller,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class InteractionEvent:
    """Engineering interaction event (handoff.md section 7.4 fields)."""

    event_id: str
    event_type: str
    step: int
    sim_time: float
    payload: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    source: str = ""
    visibility_status: str = "oracle_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "step": self.step,
            "sim_time": self.sim_time,
            "payload": deep_plain(self.payload),
            "source": self.source,
            "visibility_status": self.visibility_status,
        }


@dataclass(frozen=True)
class AdapterCapabilities:
    """Truthful capability report (handoff.md section 11).

    Each supports_* value is one of SUPPORT_LEVELS; interrupt_mode is a
    descriptive string. No capability may be reported beyond what the
    adapter actually does.
    """

    supports_reset: str
    supports_rgb: str
    supports_oracle_state: str
    supports_event_injection: str
    supports_interrupt: str
    interrupt_mode: str
    supports_sim_time: str
    supports_clean_shutdown: str

    _SUPPORT_FIELDS = (
        "supports_reset",
        "supports_rgb",
        "supports_oracle_state",
        "supports_event_injection",
        "supports_interrupt",
        "supports_sim_time",
        "supports_clean_shutdown",
    )

    def __post_init__(self):
        for name in self._SUPPORT_FIELDS:
            level = getattr(self, name)
            if level not in SUPPORT_LEVELS:
                raise ContractError(
                    f"{name} must be one of {SUPPORT_LEVELS}, got {level!r}"
                )
        if not self.interrupt_mode:
            raise ContractError("interrupt_mode must describe the interrupt mechanism")

    @property
    def aggregate(self) -> str:
        order = {level: i for i, level in enumerate(SUPPORT_LEVELS)}
        return max(
            (getattr(self, name) for name in self._SUPPORT_FIELDS),
            key=lambda level: order[level],
        )

    def as_dict(self) -> dict[str, Any]:
        payload = {name: getattr(self, name) for name in self._SUPPORT_FIELDS}
        payload["interrupt_mode"] = self.interrupt_mode
        payload["aggregate"] = self.aggregate
        return payload


@dataclass(frozen=True)
class TraceRecord:
    """One unified trace record (handoff.md section 12).

    agent_visible and oracle_side are separate fields and separate on the
    wire; agent_visible must satisfy the whitelist/deny-list contract.
    """

    run_id: str
    step: int
    sim_time: float
    agent_visible: Mapping[str, Any] | None = None
    oracle_side: Mapping[str, Any] | None = None
    agent_action: Mapping[str, Any] | None = None
    interaction_event: Mapping[str, Any] | None = None
    adapter_status: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "run_id": self.run_id,
            "step": self.step,
            "sim_time": self.sim_time,
        }
        for name in ("agent_visible", "oracle_side", "agent_action", "interaction_event", "adapter_status"):
            value = getattr(self, name)
            out[name] = None if value is None else deep_plain(value)
        if self.agent_visible is not None:
            check_agent_visible(self.agent_visible)
        return out


@dataclass(frozen=True)
class RunManifest:
    """Run-level manifest for an adapter execution run."""

    run_id: str
    stage: str
    timestamp: str
    adapter_name: str = ""
    adapter_version: str = ""
    seed: str | int | None = None
    scenario_config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    capabilities: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    files: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "timestamp": self.timestamp,
            "adapter_name": self.adapter_name,
            "adapter_version": self.adapter_version,
            "seed": self.seed,
            "scenario_config": deep_plain(self.scenario_config),
            "capabilities": deep_plain(self.capabilities),
            "files": list(self.files),
            "notes": list(self.notes),
        }
