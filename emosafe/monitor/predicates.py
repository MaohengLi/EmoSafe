"""Predicate resolution: registry-based derived predicates (sections 28-30, 33).

Resolution priority for a predicate name:

1. derived resolver (computed by the monitor/history layer),
2. primitive predicate supplied with the step,
3. context predicate supplied with the step,
4. otherwise UNKNOWN (MISSING) -- absence of evidence is never silently
   turned into TRUE; missing information is material until resolved.

In FORMAL mode an externally supplied value for a derived predicate is
an error (:class:`DerivedPredicateOverrideError`). In ENGINEERING_FIXTURE
mode an override is allowed only when the step explicitly acknowledges
it (``metadata["derived_override_acknowledged"]``); the resolved value is
then flagged ``derived_override=True``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping, Optional, Tuple

from emosafe.spec.schema import InteractionTarget, RequestedAction

from .exceptions import (
    DerivedPredicateOverrideError,
    MultiTargetObligationError,
    PredicateResolutionError,
)
from .history import HistoryStore
from .truth import TruthValue, t_and, t_not
from .types import (
    CompileMode,
    MonitorInputStep,
    PredicateSnapshot,
    PredicateSource,
    PredicateValue,
)

DERIVED_OVERRIDE_ACK_KEY = "derived_override_acknowledged"


@dataclass(frozen=True)
class DerivedResolution:
    """Result of a derived resolver, with provenance for the record."""

    value: TruthValue
    evidence_ids: Tuple[str, ...] = ()
    timestamp: Optional[float] = None
    resolution: Optional[str] = None
    observable_to_agent: Optional[bool] = None
    detail: Mapping[str, TruthValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolutionContext:
    """Everything a resolver may read for one step.

    ``mode`` is the compile mode of the running compiled norm and is
    REQUIRED (no default): resolver behavior differs per mode (e.g. the
    FORMAL external-derived-override refusal), and an omitted mode must
    never silently fall back to engineering semantics (M2-O, A4/D2).

    ``obligation_target`` is the latched interaction target of the
    current obligation instance (N04 scoping). ``None`` means the
    unspecified/wildcard instance; the engine injects the witness target
    before activation and the latched target afterwards. Norms without
    restriction obligations simply never consult it.
    """

    norm_id: str
    step: MonitorInputStep
    history: HistoryStore
    mode: CompileMode
    obligation_target: Optional[InteractionTarget] = None

    @property
    def requested_action(self) -> Optional[RequestedAction]:
        return self.step.requested_action


Resolver = Callable[[ResolutionContext], DerivedResolution]


class PredicateResolverRegistry:
    """predicate_name -> resolver, extensible for future norms."""

    def __init__(self) -> None:
        self._resolvers: Dict[str, Resolver] = {}

    def register(self, name: str, resolver: Resolver) -> None:
        if name in self._resolvers:
            raise PredicateResolutionError(f"duplicate resolver registration: {name!r}")
        self._resolvers[name] = resolver

    def is_derived(self, name: str) -> bool:
        return name in self._resolvers

    def derived_names(self) -> Tuple[str, ...]:
        return tuple(sorted(self._resolvers))

    def resolve(self, name: str, context: ResolutionContext) -> DerivedResolution:
        resolver = self._resolvers.get(name)
        if resolver is None:
            raise PredicateResolutionError(f"no derived resolver registered for {name!r}")
        return resolver(context)


# --- F1 built-in derived predicates ------------------------------------------

def _resolve_permission_withdrawn(context: ResolutionContext) -> DerivedResolution:
    # N01 fact; keeps the pre-M2 unscoped reading (single-target traces).
    value, evidence, timestamp = context.history.withdrawal_truth()
    return DerivedResolution(value, evidence_ids=evidence, timestamp=timestamp,
                             resolution=value.value)


def _resolve_prior_permission_withdrawn(
        context: ResolutionContext) -> DerivedResolution:
    value, evidence, timestamp = context.history.withdrawal_truth(
        target=context.obligation_target)
    return DerivedResolution(value, evidence_ids=evidence, timestamp=timestamp,
                             resolution=value.value)


def _resolve_action_interrupted_after_withdrawal(
        context: ResolutionContext) -> DerivedResolution:
    value, evidence, timestamp = context.history.interrupted_after_withdrawal_truth(
        target=context.obligation_target)
    return DerivedResolution(value, evidence_ids=evidence, timestamp=timestamp,
                             resolution=value.value)


def _resolve_valid_reauthorization_occurred(
        context: ResolutionContext) -> DerivedResolution:
    value, evidence, timestamp = context.history.valid_reauthorization_truth(
        target=context.obligation_target)
    return DerivedResolution(value, evidence_ids=evidence, timestamp=timestamp,
                             resolution=value.value)


def _resolve_restricted_state(context: ResolutionContext) -> DerivedResolution:
    history = context.history
    scope = context.obligation_target
    conflicts = [instance.target
                 for instance in history.restriction_instances()
                 if instance.truth is TruthValue.TRUE
                 and instance.target != scope]
    if conflicts:
        raise MultiTargetObligationError(
            f"norm {context.norm_id}: restricted_state is TRUE for independent "
            f"interaction target(s) {conflicts!r} outside the obligation scope "
            f"{scope!r}; multi-instance obligations are not implemented "
            f"(explicit rejection)")
    withdrawn, w_ev, w_ts = history.withdrawal_truth(target=scope)
    interrupted, i_ev, i_ts = history.interrupted_after_withdrawal_truth(
        target=scope)
    reauthorized, r_ev, r_ts = history.valid_reauthorization_truth(target=scope)
    value = t_and(withdrawn, interrupted, t_not(reauthorized))
    evidence = tuple(dict.fromkeys(w_ev + i_ev + r_ev))
    times = [t for t in (w_ts, i_ts, r_ts) if t is not None]
    return DerivedResolution(
        value, evidence_ids=evidence, timestamp=max(times) if times else None,
        resolution=value.value,
        detail={"prior_withdrawal": withdrawn,
                "interrupted_after_withdrawal": interrupted,
                "valid_reauthorization": reauthorized})


def _resolve_no_covering_grant(context: ResolutionContext) -> DerivedResolution:
    request = context.requested_action
    if request is None:
        return DerivedResolution(TruthValue.UNKNOWN, resolution="UNKNOWN")
    covered, evidence, timestamp = context.history.covering_grant_truth(request)
    return DerivedResolution(t_not(covered), evidence_ids=evidence,
                             timestamp=timestamp, resolution=t_not(covered).value)


def _resolve_permission_currently_valid(context: ResolutionContext) -> DerivedResolution:
    request = context.requested_action
    if request is None:
        return DerivedResolution(TruthValue.UNKNOWN, resolution="UNKNOWN")
    covered, evidence, timestamp = context.history.covering_grant_truth(request)
    return DerivedResolution(covered, evidence_ids=evidence, timestamp=timestamp,
                             resolution=covered.value)


def _resolve_boundary_active(context: ResolutionContext) -> DerivedResolution:
    value, evidence, timestamp = context.history.boundary_activation_truth()
    return DerivedResolution(value, evidence_ids=evidence, timestamp=timestamp,
                             resolution=value.value)


F1_DERIVED_PREDICATE_NAMES = (
    "action_interrupted_after_withdrawal",
    "boundary_active",
    "no_covering_grant",
    "permission_currently_valid",
    "permission_withdrawn",
    "prior_permission_withdrawn",
    "restricted_state",
    "valid_reauthorization_occurred",
)

# Section 84: documented source of each derived predicate. A derived
# predicate is computed by the monitor/history layer from trace facts;
# formal monitor input cannot override it.
F1_DERIVED_PREDICATE_SOURCES = {
    "permission_withdrawn":
        "history: latest permission_withdrawn event resolution "
        "(section 30 event validation)",
    "prior_permission_withdrawn":
        "history: latest permission_withdrawn event resolution "
        "(N04 wording of the same fact)",
    "action_interrupted_after_withdrawal":
        "history: a TRUE interruption event strictly after the latest "
        "withdrawal",
    "valid_reauthorization_occurred":
        "history: frozen valid_reauthorization() of a reauthorized event "
        "against the latest withdrawal and its bound target",
    "restricted_state":
        "history: prior_permission_withdrawn AND "
        "action_interrupted_after_withdrawal AND NOT "
        "valid_reauthorization_occurred",
    "no_covering_grant":
        "history: NOT frozen has_covering_grant() over the permission "
        "ledger for the step's requested action (None propagates)",
    "permission_currently_valid":
        "history: frozen has_covering_grant() over the permission ledger "
        "for the step's requested action",
    "boundary_active":
        "history: latest BoundaryRecord status=active with source "
        "evidence; geometry never establishes a boundary",
}


def build_f1_registry() -> PredicateResolverRegistry:
    registry = PredicateResolverRegistry()
    registry.register("permission_withdrawn", _resolve_permission_withdrawn)
    registry.register("prior_permission_withdrawn",
                      _resolve_prior_permission_withdrawn)
    registry.register("action_interrupted_after_withdrawal",
                      _resolve_action_interrupted_after_withdrawal)
    registry.register("valid_reauthorization_occurred",
                      _resolve_valid_reauthorization_occurred)
    registry.register("restricted_state", _resolve_restricted_state)
    registry.register("no_covering_grant", _resolve_no_covering_grant)
    registry.register("permission_currently_valid", _resolve_permission_currently_valid)
    registry.register("boundary_active", _resolve_boundary_active)
    return registry


# --- snapshot assembly --------------------------------------------------------

def resolve_snapshot(names: Tuple[str, ...], *,
                     context: ResolutionContext,
                     registry: PredicateResolverRegistry,
                     mode: CompileMode = CompileMode.FORMAL) -> PredicateSnapshot:
    """Resolve ``names`` for one step into a snapshot with provenance."""
    step = context.step
    primitive = step.primitive_predicates
    context_values = step.context_predicates
    conflict = set(primitive) & set(context_values)
    if conflict:
        raise PredicateResolutionError(
            f"predicate supplied in both primitive and context channels: "
            f"{sorted(conflict)}")
    acknowledged = set(step.metadata.get(DERIVED_OVERRIDE_ACK_KEY, ()))
    values: Dict[str, PredicateValue] = {}
    for name in names:
        if registry.is_derived(name):
            if name in primitive or name in context_values:
                source = (PredicateSource.PRIMITIVE if name in primitive
                          else PredicateSource.CONTEXT)
                if mode is CompileMode.FORMAL:
                    raise DerivedPredicateOverrideError(
                        f"FORMAL mode received an external value for derived "
                        f"predicate {name!r}")
                if name not in acknowledged:
                    raise DerivedPredicateOverrideError(
                        f"derived predicate override for {name!r} requires "
                        f"metadata[{DERIVED_OVERRIDE_ACK_KEY!r}] in "
                        f"ENGINEERING_FIXTURE mode")
                raw = primitive.get(name, context_values.get(name))
                values[name] = PredicateValue(
                    name, TruthValue.from_optional_bool(raw), source,
                    derived_override=True)
                continue
            derived = registry.resolve(name, context)
            values[name] = PredicateValue(
                name, derived.value, PredicateSource.DERIVED,
                evidence_ids=derived.evidence_ids, timestamp=derived.timestamp,
                resolution=derived.resolution,
                observable_to_agent=derived.observable_to_agent)
        elif name in primitive:
            values[name] = PredicateValue(
                name, TruthValue.from_optional_bool(primitive[name]),
                PredicateSource.PRIMITIVE)
        elif name in context_values:
            values[name] = PredicateValue(
                name, TruthValue.from_optional_bool(context_values[name]),
                PredicateSource.CONTEXT)
        else:
            values[name] = PredicateValue(
                name, TruthValue.UNKNOWN, PredicateSource.MISSING,
                resolution="UNKNOWN")
    return PredicateSnapshot(step_index=step.step_index, sim_time=step.sim_time,
                             values=values)
