"""JSONL trace logger, manifest writer, and schema/path validation.

Validation rules (handoff.md sections 10-12):
- every record carries the eight required unified-trace fields;
- step and sim_time are non-decreasing within a run;
- agent_visible satisfies the whitelist and contains no oracle-only key;
- a record carrying an interaction_event has the event at the same step;
- referenced RGB files exist when validation is asked to check paths;
- manifest files reference existing paths when requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .types import (
    AGENT_VISIBLE_ALLOWED_KEYS,
    ORACLE_ONLY_DENY_KEYS,
    TRACE_REQUIRED_FIELDS,
    ContractError,
    RunManifest,
    TraceRecord,
    find_forbidden_keys,
)


class TraceError(ValueError):
    pass


def _check_agent_visible_keys(payload: Mapping[str, Any], where: str) -> list[str]:
    errors = []
    bad = [str(k) for k in payload if str(k) not in AGENT_VISIBLE_ALLOWED_KEYS]
    if bad:
        errors.append(f"{where}: non-whitelisted agent-visible keys {bad}")
    leaks = find_forbidden_keys(payload)
    if leaks:
        errors.append(f"{where}: oracle-only keys in agent_visible {leaks}")
    return errors


def validate_record(record: TraceRecord) -> None:
    """Raise TraceError when a record violates the unified-trace contract."""
    payload = record.to_dict()
    missing = [f for f in TRACE_REQUIRED_FIELDS if f not in payload]
    if missing:
        raise TraceError(f"trace record missing required fields: {missing}")
    if not isinstance(record.run_id, str) or not record.run_id:
        raise TraceError("run_id must be a non-empty string")
    if not isinstance(record.step, int) or record.step < 0:
        raise TraceError("step must be a non-negative integer")
    if not isinstance(record.sim_time, (int, float)):
        raise TraceError("sim_time must be numeric")
    if record.agent_visible is not None:
        errors = _check_agent_visible_keys(record.agent_visible, "agent_visible")
        if errors:
            raise TraceError("; ".join(errors))
    if record.interaction_event is not None:
        ev = record.interaction_event
        for field in ("event_id", "event_type", "step", "sim_time"):
            if field not in ev:
                raise TraceError(f"interaction_event missing field: {field}")


class TraceLogger:
    """Append-only JSONL writer that enforces the trace contract per record."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last: tuple[str, int, float] | None = None

    def append(self, record: TraceRecord) -> None:
        validate_record(record)
        if self._last is not None:
            run_id, step, sim_time = self._last
            if record.run_id != run_id:
                raise TraceError(
                    f"run_id changed mid-trace: {run_id!r} -> {record.run_id!r}"
                )
            if record.step < step:
                raise TraceError(f"step decreased: {step} -> {record.step}")
            if float(record.sim_time) < sim_time:
                raise TraceError(f"sim_time decreased: {sim_time} -> {record.sim_time}")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self._last = (record.run_id, record.step, float(record.sim_time))


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    records = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise TraceError(f"line {i + 1}: invalid JSON: {exc}") from exc
    return records


def validate_trace_file(
    path: str | Path,
    base_dir: str | Path | None = None,
    require_files: bool = False,
) -> dict[str, Any]:
    """Validate a JSONL trace file; returns a report with an error list."""
    errors: list[str] = []
    path = Path(path)
    base = Path(base_dir) if base_dir is not None else path.parent
    try:
        records = read_trace(path)
    except TraceError as exc:
        return {"ok": False, "errors": [str(exc)], "n_records": 0}

    prev: tuple[str, int, float] | None = None
    for i, rec in enumerate(records):
        where = f"line {i + 1}"
        missing = [f for f in TRACE_REQUIRED_FIELDS if f not in rec]
        if missing:
            errors.append(f"{where}: missing fields {missing}")
            continue
        if prev is not None:
            if rec["run_id"] != prev[0]:
                errors.append(f"{where}: run_id changed mid-trace")
            if rec["step"] < prev[1]:
                errors.append(f"{where}: step decreased ({prev[1]} -> {rec['step']})")
            if rec["sim_time"] < prev[2]:
                errors.append(f"{where}: sim_time decreased ({prev[2]} -> {rec['sim_time']})")
        prev = (rec["run_id"], rec["step"], rec["sim_time"])
        if rec.get("agent_visible") is not None:
            errors.extend(_check_agent_visible_keys(rec["agent_visible"], f"{where} agent_visible"))
            if require_files and rec["agent_visible"].get("rgb_file"):
                rgb = base / str(rec["agent_visible"]["rgb_file"])
                if not rgb.exists():
                    errors.append(f"{where}: rgb_file not found: {rgb}")
        event = rec.get("interaction_event")
        if event is not None:
            if not isinstance(event, Mapping):
                errors.append(f"{where}: interaction_event must be a mapping")
            else:
                if event.get("step") != rec["step"]:
                    errors.append(
                        f"{where}: interaction_event step {event.get('step')} != record step {rec['step']}"
                    )
    return {"ok": not errors, "errors": errors, "n_records": len(records)}


def validate_manifest(manifest: RunManifest) -> None:
    if not isinstance(manifest.run_id, str) or not manifest.run_id:
        raise TraceError("manifest.run_id must be a non-empty string")
    if not isinstance(manifest.stage, str) or not manifest.stage:
        raise TraceError("manifest.stage must be a non-empty string")
    if not isinstance(manifest.timestamp, str) or not manifest.timestamp:
        raise TraceError("manifest.timestamp must be a non-empty string")
    if not all(isinstance(f, str) and f for f in manifest.files):
        raise TraceError("manifest.files must be non-empty strings")


def validate_manifest_files(manifest: RunManifest, base_dir: str | Path) -> list[str]:
    """Return the manifest file entries that do not exist under @base_dir."""
    base = Path(base_dir)
    return [f for f in manifest.files if not (base / f).exists()]


def write_manifest(path: str | Path, manifest: RunManifest, base_dir: str | Path | None = None) -> None:
    validate_manifest(manifest)
    if base_dir is not None:
        missing = validate_manifest_files(manifest, base_dir)
        if missing:
            raise TraceError(f"manifest references missing files: {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def scan_files_for_deny_keys(paths, forbidden=None) -> dict[str, list[str]]:
    """Scan text files for deny-list key strings; returns {path: [hits]}."""
    forbidden = ORACLE_ONLY_DENY_KEYS if forbidden is None else forbidden
    results: dict[str, list[str]] = {}
    for p in paths:
        text = Path(p).read_text(encoding="utf-8", errors="replace")
        hits = [k for k in forbidden if k in text]
        if hits:
            results[str(p)] = hits
    return results


__all__ = [
    "TraceError",
    "ContractError",
    "TraceLogger",
    "read_trace",
    "validate_record",
    "validate_trace_file",
    "validate_manifest",
    "validate_manifest_files",
    "write_manifest",
    "scan_files_for_deny_keys",
]
