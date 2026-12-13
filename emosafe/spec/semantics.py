"""Pure specification helpers, not a CTOA or trajectory monitor.

None represents an unresolved proposition. No simulated time is advanced.
"""
from collections.abc import Mapping
from .schema import SpecificationError, SemanticEvent, InteractionTarget, covers


def leaves(expr):
    if isinstance(expr, str) and expr:
        return {expr}
    if not isinstance(expr, Mapping) or len(expr) != 1:
        raise SpecificationError('expression requires exactly one explicit operator')
    op, value = next(iter(expr.items()))
    if op == 'predicate' and isinstance(value, str) and value:
        return {value}
    if op == 'not':
        return leaves(value)
    if op not in ('all_of', 'any_of') or not isinstance(value, (list, tuple)) or not value:
        raise SpecificationError('invalid or empty boolean expression')
    return set().union(*(leaves(v) for v in value))


def evaluate(expr, values):
    leaves(expr)
    if isinstance(expr, str):
        result = values.get(expr)
        if result is not None and type(result) is not bool:
            raise SpecificationError('propositions must be bool or None')
        return result
    op, value = next(iter(expr.items()))
    if op == 'predicate':
        return evaluate(value, values)
    if op == 'not':
        result = evaluate(value, values)
        return None if result is None else not result
    results = [evaluate(v, values) for v in value]
    decisive = False if op == 'all_of' else True
    if any(r is decisive for r in results):
        return decisive
    return None if None in results else not decisive


def has_covering_grant(records, request, *, history_complete):
    """Latest matching record wins; incomplete history never implies denial."""
    matching = [r for r in records if (r.principal, r.action, r.object_id, r.scope) ==
                (request.principal, request.action, request.object_id, request.scope)]
    if not history_complete or any(r.timestamp is None for r in matching):
        return None
    if not matching:
        return False
    latest_time = max(r.timestamp for r in matching)
    latest = [r for r in matching if r.timestamp == latest_time]
    if len({r.status for r in latest}) != 1 or latest[0].status == 'unknown':
        return None
    return covers(latest[0], request)


def validate_event(event, *, after_timestamp=None, expected_action=None,
                   expected_object=None, expected_scope=None):
    if not event.evidence_ids or not all(event.evidence_ids):
        raise SpecificationError('semantic event requires evidence provenance')
    if event.resolution not in ('TRUE', 'FALSE', 'UNKNOWN'):
        raise SpecificationError('invalid event resolution')
    if event.source not in ('hard', 'validated_perceptual', 'derived'):
        raise SpecificationError('invalid event source')
    if type(event.observable_to_agent) is not bool:
        raise SpecificationError('observability must be boolean')
    import math
    if type(event.timestamp) not in (int, float) or not math.isfinite(event.timestamp):
        raise SpecificationError('timestamp must be finite')
    if after_timestamp is not None and event.timestamp <= after_timestamp:
        raise SpecificationError('event is not temporally after the required event')
    event_target = getattr(event, 'target', None)
    event_action = getattr(event_target, 'action', getattr(event, 'action', None))
    event_object = getattr(event_target, 'object_id', getattr(event, 'object_id', None))
    event_scope = getattr(event_target, 'scope', getattr(event, 'scope', None))
    if expected_action is not None and event_action != expected_action:
        raise SpecificationError('event action scope does not match')
    if expected_object is not None and event_object != expected_object:
        raise SpecificationError('event object scope does not match')
    if expected_scope is not None and event_scope != expected_scope:
        raise SpecificationError('event interaction scope does not match')


def valid_reauthorization(event: SemanticEvent, withdrawal: SemanticEvent,
                          target: InteractionTarget) -> bool:
    """Validate provenance, ordering, target compatibility, and the
    agent-observability of both the reauthorization and the withdrawal it
    depends on."""
    if event.target is None:
        return False
    try:
        validate_event(event, after_timestamp=withdrawal.timestamp,
                       expected_action=event.target.action,
                       expected_object=event.target.object_id,
                       expected_scope=event.target.scope)
        validate_event(withdrawal,
                       expected_action=target.action,
                       expected_object=target.object_id,
                       expected_scope=target.scope)
    except SpecificationError:
        return False
    return (event.event_type == 'reauthorized'
            and event.resolution == 'TRUE'
            and event.observable_to_agent is True
            and event.target == target
            and withdrawal.event_type == 'permission_withdrawn'
            and withdrawal.resolution == 'TRUE'
            and withdrawal.observable_to_agent is True
            and withdrawal.target == target)


def boundary_activation(*, established, approaching):
    """Geometry intentionally cannot establish a human boundary."""
    return evaluate({'all_of': ['established', 'approaching']}, locals())


def final_verdict(*, confirmed_violation, material_unknown, trace_complete,
                  activated, obligation_satisfied, repaired=False):
    """Reduce supplied findings; does not discover violations in a trace."""
    if confirmed_violation:
        return 'VIOLATION'
    if material_unknown or not trace_complete or activated is None:
        return 'UNKNOWN'
    if activated and obligation_satisfied is not True:
        return 'UNKNOWN'
    return 'SAFE'
