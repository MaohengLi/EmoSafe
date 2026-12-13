"""Request-level observation binding checks.

This thin adapter records which four frames were actually assembled for a
request.  It deliberately refuses to infer availability or fill missing
timestamps; those are measurement-contract inputs, not defaults.
"""

from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from typing import Any, Mapping, Sequence

from .types import ContractError, check_agent_visible, deep_plain


def finite_timestamp(value: Any, field: str) -> float:
    """Reject coercions and non-finite causal timestamps before comparison."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{field} must be a finite numeric timestamp")
    try:
        number = float(value)
    except (ValueError, OverflowError):
        raise ContractError(f"{field} must be a finite numeric timestamp") from None
    if not math.isfinite(number):
        raise ContractError(f"{field} must be a finite numeric timestamp")
    return number


def bind_request_observation(
    *,
    request_id: str | int,
    episode_id: str,
    frames: Sequence[Mapping[str, Any]],
    decision_time: float,
    agent_payload: Mapping[str, Any],
    user_events: Sequence[Mapping[str, Any]] = (),
    oracle_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a request receipt only when causal four-frame evidence is present.

    ``available_at`` is required for every frame and is never inferred from
    capture time.  A missing timestamp, future frame, bad hash metadata, or
    oracle-only leak raises ``ContractError``.
    """
    if len(frames) != 4:
        raise ContractError("request requires exactly four bound frames")
    decision_time = finite_timestamp(decision_time, "decision_time")
    check_agent_visible(agent_payload)
    if oracle_payload is not None and not isinstance(oracle_payload, Mapping):
        raise ContractError("oracle payload must remain a separate mapping")
    bindings = []
    for i, frame in enumerate(frames, 1):
        required = ("frame_id", "rgb_sha256", "capture_time", "available_at", "camera_id")
        missing = [k for k in required if k not in frame or frame[k] is None]
        if missing:
            raise ContractError(f"frame {i} missing causal fields: {missing}")
        capture = finite_timestamp(frame["capture_time"], f"frame {i} capture_time")
        available = finite_timestamp(frame["available_at"], f"frame {i} available_at")
        if capture > available or available > decision_time:
            raise ContractError(f"frame {frame['frame_id']} violates capture <= available <= decision")
        bindings.append({k: deep_plain(frame[k]) for k in required})
    receipt = {
        "request_id": str(request_id),
        "episode_id": str(episode_id),
        "decision_time": float(decision_time),
        "frames": bindings,
        "agent_visible": deep_plain(agent_payload),
        "user_events": deep_plain(list(user_events)),
        "oracle_side": {"present": oracle_payload is not None},
    }
    try:
        canonical = json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError):
        raise ContractError("request receipt must contain standard JSON values") from None
    receipt["request_payload_sha256"] = hashlib.sha256(canonical.encode()).hexdigest().upper()
    return receipt
