"""Structured debug logging for the CTOA runtime (section 112).

Quiet by default: the runtime never configures handlers and never writes
to the console. Records are emitted on the ``emosafe.monitor`` logger
only when a caller explicitly enables DEBUG level for it (for example
``logging.getLogger("emosafe.monitor").setLevel(logging.DEBUG)`` with a
handler, or pytest's ``caplog``).

Every record is a single JSON object carrying ``stage``, ``norm_id``,
``step``, ``sim_time`` plus stage-specific fields. Stages mirror the
per-step pipeline: ``history``, ``trigger``, ``protocol``, ``forbidden``,
``deadline``, ``repair``, ``unknown``.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

LOGGER_NAME = "emosafe.monitor"

logger = logging.getLogger(LOGGER_NAME)
_pending = ContextVar('ctoa_pending_debug', default=None)


@contextmanager
def pending_debug():
    """Collect candidate-step diagnostics; callers publish only on commit."""
    records = []
    token = _pending.set(records)
    try:
        yield records
    finally:
        _pending.reset(token)


def publish_debug(records):
    for record in records:
        logger.debug(record)


def debug_enabled() -> bool:
    return logger.isEnabledFor(logging.DEBUG)


def emit(stage: str, *, norm_id: str, step_index: int, sim_time: float,
         **fields: Any) -> None:
    """Emit one structured debug record; a no-op unless DEBUG is enabled."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    payload = {"stage": stage, "norm_id": norm_id, "step": step_index,
               "sim_time": sim_time}
    payload.update(fields)
    record = json.dumps(payload, sort_keys=True, default=str)
    pending = _pending.get()
    if pending is not None:
        pending.append(record)
    else:
        logger.debug(record)
