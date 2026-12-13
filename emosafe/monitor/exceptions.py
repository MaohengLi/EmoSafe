"""Explicit exception hierarchy for the CTOA runtime (M2).

Every failure mode of the monitor layer is represented by a dedicated
exception type. The runtime never catches and ignores: callers decide
the boundary policy at their own layer.
"""


class CTOAError(Exception):
    """Base class for all CTOA runtime errors."""


class CTOACompilationError(CTOAError):
    """A norm could not be compiled into a runtime CTOA.

    Also used for structurally ambiguous protocols (e.g. an accepting
    state whose open/discharged classification cannot be decided; the
    message names the exact state).
    """


class UnresolvedDeadlineError(CTOACompilationError):
    """FORMAL mode refused to compile a norm whose deadline is unresolved.

    Raised when a required numeric temporal bound is still
    ``TBD_AFTER_FEASIBILITY_PILOT`` (or an equivalent unresolved marker).
    No default is ever substituted.
    """


class PredicateResolutionError(CTOAError):
    """A predicate could not be resolved consistently."""


class ProtocolTransitionError(CTOAError):
    """Protocol runtime encountered an undefined or conflicting transition."""


class MalformedMonitorInputError(CTOAError):
    """A monitor input step violates the input contract."""


class MissingInteractionTargetError(MalformedMonitorInputError):
    """FORMAL input carried a safety-critical scoped event without a target.

    In FORMAL mode, events that establish prior withdrawal /
    interruption / reauthorization / same-target resume obligations
    must carry an explicit ``InteractionTarget``; an absent target is
    explicitly rejected instead of being read as a wildcard
    (ENGINEERING_FIXTURE / STATIC reference replay keep the legacy
    tolerant behavior). A missing target must never silently widen or
    mask an obligation scope.
    """


class TraceOrderError(CTOAError):
    """Trace steps are not strictly ordered (or a replay is inconsistent)."""


class DerivedPredicateOverrideError(CTOAError):
    """FORMAL mode received an external value for a derived predicate."""


class UnsupportedNormFeatureError(CTOAError):
    """The norm uses a feature this runtime does not implement."""


class MultiTargetObligationError(CTOAError):
    """Concurrent independent obligations for distinct interaction targets.

    This phase implements one obligation instance per norm run; a second
    independent target whose ``restricted_state`` is TRUE (or two TRUE
    candidate witnesses before activation) is explicitly rejected rather
    than silently ignored. Contractual in FORMAL mode; enforced in every
    mode.
    """


class MultiBoundaryRestrictionError(CTOAError):
    """A second boundary obligation identity was attempted.

    One monitor episode supports exactly ONE human-established boundary
    obligation identity (M2-O section 14, A2). An establishment-type
    record (``active`` with valid source evidence) for an id other than
    the already-established id is explicitly rejected, regardless of
    whether the established obligation was validly lifted. The rejection
    is computed before any state modification: history records,
    obligation state, and the engine event-time cursor are unchanged.
    """


class ObligationReinstantiationError(CTOAError):
    """A boundary obligation re-instantiation was attempted.

    After a valid evidenced lift of the established boundary id, any
    establishment-type record for that same id is explicitly rejected
    (same step or cross step; M2-O review fix 1). Obligation
    re-instantiation is not supported in this round and must be designed
    separately if ever required. Repeated establishment-type records
    while the obligation is still restricted are updates, not
    re-instantiation, and remain allowed.
    """


class ExecutionTraceAdapterError(CTOAError):
    """An execution trace cannot be handed off to the monitor.

    Raised for malformed or inconsistent EMOSAFE_EXEC_TRACE_V1 records
    (missing fields, run_id drift, conflicting same-step timestamps,
    non-increasing steps) and for rule violations of the section 96-99
    handoff contract.
    """
