"""Shared structural validation at monitor data entrances (no evidence calibration)."""
from collections.abc import Sequence
from dataclasses import replace

from .exceptions import MalformedMonitorInputError


def evidence_ids(value, *, field_name='evidence_ids', allow_empty=True,
                 error_type=MalformedMonitorInputError):
    """Return a snapshot of a sequence of nonblank string IDs.

    Validate before tuple conversion so strings cannot become character IDs.
    This checks representation only, not scientific validity or registration.
    """
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise error_type(f'{field_name} must be a sequence of nonempty string IDs')
    snapshot = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in snapshot):
        raise error_type(f'{field_name} entries must be nonempty string IDs')
    if not allow_empty and not snapshot:
        raise error_type(f'{field_name} requires nonempty evidence provenance')
    return snapshot


def source_evidence_ids(value, *, error_type=MalformedMonitorInputError):
    """Compatible boundary wrapper: empty means no evidence, never a lift."""
    return evidence_ids(value, field_name='source_evidence', error_type=error_type)


def snapshot_step_evidence(step):
    """Validate and detach provenance for both engine and direct history ingress."""
    return replace(step,
        history_updates=tuple(replace(record, evidence_ids=evidence_ids(
            record.evidence_ids)) for record in step.history_updates),
        boundary_updates=tuple(replace(record, source_evidence=source_evidence_ids(
            record.source_evidence)) for record in step.boundary_updates),
        semantic_events=tuple(replace(event, evidence_ids=evidence_ids(
            event.evidence_ids, allow_empty=False)) for event in step.semantic_events))
