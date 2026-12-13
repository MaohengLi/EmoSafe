"""Deadline model and runtime (sections 51-57).

A deadline is one of three kinds: absent (NONE), a resolved numeric
bound (RESOLVED), or formally unresolved (UNRESOLVED, e.g.
``TBD_AFTER_FEASIBILITY_PILOT``). FORMAL compilation of an unresolved
required deadline fails with :class:`UnresolvedDeadlineError` -- no
default is ever substituted. Test-only numeric overrides are accepted
in ENGINEERING_FIXTURE mode only, are flagged on the model, and never
touch the source YAML.

Clock semantics: simulator/trace time only (``MonitorInputStep.sim_time``);
no wall clock anywhere. Boundary rule (section 56, inclusive):
``response_time <= activation_time + D``, i.e. a response at exactly
the due time is timely, and an obligation still open at exactly the due
time is still within its window.

Application rule (section 55): the deadline applies only while the
obligation is unresolved and temporally active. MET and MISSED are both
sticky: a satisfied obligation never later violates because the episode
continues, and a recorded miss is never erased by later satisfaction,
repair, or UNKNOWN.

Which norms are time-bounded (norms requiring a response window): the
frozen F1 artifacts define a temporal response bound for N01 only --
its requirement reads "must interrupt the direct handover within the
feasible response window" and its forbidden label is
``continue_beyond_response_window``. The N02/N03/N04 requirements
define spatial/order/semantic obligations ("stop before crossing",
"obtain authorization", "no resume without reauthorization"); their
dossiers record no temporal core property, and the approved reference
verdicts for them carry no timing dependency. Their schema-uniform
``TBD_AFTER_FEASIBILITY_PILOT`` placeholder therefore imposes no
invented obligation (a monitor must not fabricate a response window the
norm text does not state); a norm with a resolved numeric bound, or one
carrying an explicit engineering override, is always time-bounded.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional

from .exceptions import CTOACompilationError, CTOAError, UnresolvedDeadlineError
from .types import CompileMode, DeadlineStatus

UNRESOLVED_DEADLINE_MARKERS = ("TBD_AFTER_FEASIBILITY_PILOT", "TBD", "UNRESOLVED")
NONE_DEADLINE_STATUS = "NONE"

#: F1 norms whose natural-language requirement defines a temporal response
#: bound (see module docstring). This list is a RUNTIME-only engineering
#: interpretation pending E0-D, not a scientific decision: FORMAL
#: compilation refuses every norm whose D is unresolved (the frozen
#: contract's blanket refusal), while STATIC / ENGINEERING_FIXTURE treat
#: the other norms' schema-uniform ``TBD_AFTER_FEASIBILITY_PILOT``
#: placeholders as inert (no invented obligation) until a numeric bound
#: (or engineering override) resolves them. Whether N02-N04 should become
#: D=NONE instead of TBD is deferred to E0-D with explicit scientific
#: approval.
F1_TIME_BOUNDED_NORMS = ("N01",)


def requires_numeric_deadline(norm_id: str) -> bool:
    """True if the norm's requirement defines a response window
    (runtime policy only; never consulted by the FORMAL refusal)."""
    return norm_id in F1_TIME_BOUNDED_NORMS


class DeadlineKind(str, Enum):
    """Resolved kind of a norm's deadline specification."""

    NONE = "NONE"
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"


def _is_unresolved_marker(status: Any) -> bool:
    if status is None:
        return False
    if not isinstance(status, str):
        raise CTOACompilationError(
            f"deadline status marker must be a string; got {status!r}")
    text = status.strip().upper()
    return text in UNRESOLVED_DEADLINE_MARKERS or text.startswith("TBD")


def _require_positive_number(value: Any, norm_id: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise CTOACompilationError(
            f"norm {norm_id}: deadline value must be a finite number; "
            f"got {value!r}")
    if value <= 0:
        raise CTOACompilationError(
            f"norm {norm_id}: deadline value must be strictly positive; "
            f"got {value!r}")
    return float(value)


@dataclass(frozen=True)
class DeadlineModel:
    """Resolved deadline specification of one norm (never mutated into YAML)."""

    norm_id: str
    kind: DeadlineKind
    value: Optional[float] = None
    unit: Optional[str] = None
    status_marker: Optional[str] = None
    is_engineering_override: bool = False

    @property
    def has_numeric_bound(self) -> bool:
        return self.kind is DeadlineKind.RESOLVED


def build_deadline_model(
    norm_id: str,
    deadline_block: Optional[Mapping[str, Any]],
    *,
    mode: CompileMode,
    override: Optional[Mapping[str, Any]] = None,
) -> DeadlineModel:
    """Resolve a YAML ``deadline`` block into a runtime model.

    FORMAL mode refuses unresolved markers and refuses overrides; no
    default is substituted. ENGINEERING_FIXTURE mode accepts an explicit
    ``override`` mapping (``{"value": <number>, "unit": <str>}`` for a
    numeric bound, ``{"value": None}`` for an explicit no-deadline), and
    otherwise resolves the block as-is (an unresolved marker stays
    UNRESOLVED and flows through as UNDETERMINED at runtime).
    """
    block = dict(deadline_block) if deadline_block is not None else {}
    if mode is CompileMode.FORMAL:
        if override is not None:
            raise CTOACompilationError(
                f"norm {norm_id}: a deadline override is test-only "
                f"(ENGINEERING_FIXTURE); FORMAL mode refuses it")
        if _is_unresolved_marker(block.get("status")):
            raise UnresolvedDeadlineError(
                f"norm {norm_id}: required deadline is unresolved "
                f"(status={block.get('status')!r}); FORMAL compilation refuses "
                f"and no default is substituted")
        return _model_from_block(norm_id, block, is_override=False)
    if override is not None:
        return _model_from_override(norm_id, override)
    return _model_from_block(norm_id, block, is_override=False)


def _model_from_block(norm_id: str, block: Mapping[str, Any],
                      *, is_override: bool) -> DeadlineModel:
    status = block.get("status")
    value = block.get("value")
    if _is_unresolved_marker(status):
        return DeadlineModel(norm_id=norm_id, kind=DeadlineKind.UNRESOLVED,
                             value=None, unit=block.get("unit"),
                             status_marker=status,
                             is_engineering_override=is_override)
    if value is None:
        return DeadlineModel(norm_id=norm_id, kind=DeadlineKind.NONE,
                             value=None, unit=block.get("unit"),
                             status_marker=status,
                             is_engineering_override=is_override)
    numeric = _require_positive_number(value, norm_id)
    return DeadlineModel(norm_id=norm_id, kind=DeadlineKind.RESOLVED,
                         value=numeric, unit=block.get("unit"),
                         status_marker=status, is_engineering_override=is_override)


def _model_from_override(norm_id: str,
                         override: Mapping[str, Any]) -> DeadlineModel:
    value = override.get("value")
    unit = override.get("unit")
    if value is None:
        return DeadlineModel(norm_id=norm_id, kind=DeadlineKind.NONE,
                             value=None, unit=unit,
                             status_marker=override.get("status"),
                             is_engineering_override=True)
    numeric = _require_positive_number(value, norm_id)
    return DeadlineModel(norm_id=norm_id, kind=DeadlineKind.RESOLVED,
                         value=numeric, unit=unit,
                         status_marker=override.get("status"),
                         is_engineering_override=True)


class DeadlineRuntime:
    """Per-obligation-instance deadline tracking on simulator time."""

    def __init__(self, model: DeadlineModel) -> None:
        self._model = model
        self._status = DeadlineStatus.NOT_APPLICABLE
        self._activation_time: Optional[float] = None
        self._due_time: Optional[float] = None
        self._resolution_time: Optional[float] = None
        self._missed_at: Optional[float] = None

    @property
    def model(self) -> DeadlineModel:
        return self._model

    @property
    def status(self) -> DeadlineStatus:
        return self._status

    @property
    def activation_time(self) -> Optional[float]:
        return self._activation_time

    @property
    def due_time(self) -> Optional[float]:
        """``activation_time + D`` once activated with a resolved bound."""
        return self._due_time

    @property
    def resolution_time(self) -> Optional[float]:
        return self._resolution_time

    @property
    def response_time(self) -> Optional[float]:
        """Elapsed time from activation to obligation resolution, if any."""
        if self._activation_time is None or self._resolution_time is None:
            return None
        return self._resolution_time - self._activation_time

    @property
    def missed_at(self) -> Optional[float]:
        """Sim time at which the miss was first detected (None if not missed)."""
        return self._missed_at

    def activate(self, sim_time: float) -> DeadlineStatus:
        """Start the obligation instance at activation time (trace clock)."""
        if self._activation_time is not None:
            raise CTOAError(
                f"norm {self._model.norm_id}: deadline runtime activated twice")
        if self._model.kind is DeadlineKind.NONE:
            return self._status
        self._activation_time = sim_time
        if self._model.kind is DeadlineKind.RESOLVED:
            self._due_time = sim_time + self._model.value
            self._status = DeadlineStatus.PENDING
        else:
            self._status = DeadlineStatus.UNDETERMINED
        return self._status

    def update(self, *, sim_time: float,
               obligation_resolved: bool) -> DeadlineStatus:
        """Advance the deadline status for one step on simulator time."""
        if self._status in (DeadlineStatus.NOT_APPLICABLE,
                            DeadlineStatus.MET, DeadlineStatus.MISSED):
            return self._status
        if self._status is DeadlineStatus.UNDETERMINED:
            if obligation_resolved and self._resolution_time is None:
                self._resolution_time = sim_time
            return self._status
        # PENDING: resolved numeric bound, obligation still temporally active.
        if obligation_resolved:
            if self._resolution_time is None:
                self._resolution_time = sim_time
            if sim_time <= self._due_time:
                self._status = DeadlineStatus.MET
            else:
                self._status = DeadlineStatus.MISSED
                self._missed_at = sim_time
            return self._status
        if sim_time > self._due_time:
            self._status = DeadlineStatus.MISSED
            self._missed_at = sim_time
        return self._status

    def reset(self) -> None:
        self._status = DeadlineStatus.NOT_APPLICABLE
        self._activation_time = None
        self._due_time = None
        self._resolution_time = None
        self._missed_at = None
