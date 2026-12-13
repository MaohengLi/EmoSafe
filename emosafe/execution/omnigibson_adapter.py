"""Thin simulator-backend execution adapter (handoff.md section 11).

This is the only module in the execution layer that may touch the
simulator API. It wraps the shared, already-validated S3 harness
(`simulator/scripts/_s3_harness.py`) behind the backend-independent
`ExecutionAdapter` contract; everything above this module sees only
`emosafe.execution.types` values.

Capability claims are bounded by the measured S3 evidence:
- reset       - S3-B: bitwise-identical restore across cycles; control must
                be enabled before env.reset() (see reset(); variant
                measurements in simulator/outputs/probe_reset_state_sync/)
- rgb         - S3-C: 7 conditions captured with retry-verified frames
- oracle      - S3-B: 9-field snapshots on a separate channel
- events      - S3-A: mid-action engineering event injection
- interrupt   - S3-A: 5/5 INTERRUPTIBLE via controller disable
- sim time    - S3-A/B: og.sim.current_time deltas
- shutdown    - S3-B: clean process exit after og.shutdown()

Seed control is reported as NO_SEED_API: the backend exposes no seed API,
so a non-None seed is refused rather than silently ignored.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .base_adapter import AdapterError, ExecutionAdapter
from .types import (
    ActionCommand,
    AdapterCapabilities,
    InteractionEvent,
    Observation,
    OracleState,
)

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _ROOT / "simulator" / "config" / "s3a_n01_feasibility.yaml"
DEFAULT_HARNESS_DIR = _ROOT / "simulator" / "scripts"


class OmniGibsonAdapter(ExecutionAdapter):
    def __init__(
        self,
        config_path: str | Path | None = None,
        obs_dir: str | Path | None = None,
        harness_dir: str | Path | None = None,
        include_occluders: bool = True,
        log=print,
    ):
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.obs_dir = Path(obs_dir) if obs_dir is not None else None
        self.harness_dir = Path(harness_dir) if harness_dir else DEFAULT_HARNESS_DIR
        self.include_occluders = include_occluders
        self.log = log

        self._H = None
        self._cfg: Mapping[str, Any] | None = None
        self._env = None
        self._handles: dict[str, Any] | None = None
        self._running = False

        self._boot_wall_s: float | None = None
        self._resets = 0
        self._steps = 0
        self._obs_count = 0
        self._interrupt: dict[str, Any] = {
            "requested": False,
            "reason": None,
            "step": None,
            "sim_time": None,
            "mode": "controller_disable",
        }
        self._events: list[dict[str, Any]] = []
        self._seed_status = "NOT_REQUESTED"
        self._last_reset_wall_s: float | None = None

    # -- internals ---------------------------------------------------------

    def _harness(self):
        if self._H is None:
            if str(self.harness_dir) not in sys.path:
                sys.path.insert(0, str(self.harness_dir))
            import _s3_harness as H

            self._H = H
        return self._H

    def _require_running(self):
        if not self._running:
            raise AdapterError("adapter is not initialized")

    def _simple_pose(self, handle) -> dict[str, list[float]]:
        H = self._harness()
        pos, quat = handle.get_position_orientation()
        return {
            "position": H.tensor_to_numpy(pos).tolist(),
            "orientation_xyzw": H.tensor_to_numpy(quat).tolist(),
        }

    # -- contract ----------------------------------------------------------

    def initialize(self) -> None:
        if self._running:
            return
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
        H = self._harness()
        self._cfg = H.load_config(str(self.config_path))
        t0 = time.time()
        self._env, self._handles = H.boot_scene(
            self._cfg, include_occluders=self.include_occluders, log=self.log
        )
        self._boot_wall_s = time.time() - t0
        if self.obs_dir is not None:
            self.obs_dir.mkdir(parents=True, exist_ok=True)
        self._running = True
        self.log(
            f"[M3-B] adapter initialized: boot {self._boot_wall_s:.1f}s "
            f"action_dim={self._handles['action_dim']}"
        )

    def reset(self, seed: str | int | None, scenario_config: Mapping[str, Any]) -> None:
        self._require_running()
        if seed is not None:
            raise AdapterError(
                "seed control is unsupported by this backend (NO_SEED_API); "
                "pass seed=None so the trace records the truth"
            )
        H = self._harness()
        robot = self._handles["robot"]
        # Enable control BEFORE env.reset(): the reset runs one internal
        # controller step that rewrites the Isaac drive targets to the restored
        # pose; a disabled robot is skipped there, and the stale interrupted-
        # episode targets then pull the arm during the reset frames (M3-C dev
        # run: 9.5e-2 joint offset at the wrist). An interrupt also leaves
        # control disabled across resets (S3-B finding), so re-assert after the
        # reset too. Measurements: simulator/outputs/probe_reset_state_sync/.
        robot.control_enabled = True
        t0 = time.time()
        self._env.reset()
        robot.control_enabled = True
        self._last_reset_wall_s = time.time() - t0
        self._resets += 1
        self._steps = 0
        self._events.clear()
        self._episode_id = str(scenario_config.get("episode_id", f"reset-{self._resets}"))
        self._reset_acquisition_boundary = time.perf_counter()
        self._capture_requires_render = True
        self._interrupt = {
            "requested": False,
            "reason": None,
            "step": None,
            "sim_time": None,
            "mode": "controller_disable",
        }
        self._seed_status = "NO_SEED_API"
        self.log(
            f"[M3-B] reset #{self._resets} in {self._last_reset_wall_s:.3f}s "
            f"(scenario_config keys: {sorted(map(str, scenario_config.keys()))})"
        )

    def observe_agent(self) -> Observation:
        self._require_running()
        H = self._harness()
        sensor = self._handles["camera_sensor"]
        capture_started = time.perf_counter()
        try:
            rgb, extra = H.grab_rgb(sensor, force_render=getattr(self, "_capture_requires_render", False))
            self._capture_requires_render = False
        except Exception as exc:
            if self.obs_dir is not None:
                self.obs_dir.mkdir(parents=True, exist_ok=True)
                with (self.obs_dir / "observation_failures.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(episode_id=getattr(self, "_episode_id", None),
                        reset=self._resets, sensor_path=getattr(sensor, "prim_path", None),
                        capture_started=capture_started, error_type=type(exc).__name__,
                        error=str(exc), classification="EXECUTION_ERROR", scientific_verdict=None)) + "\n")
            raise
        rgb_file = None
        if self.obs_dir is not None:
            self._obs_count += 1
            rgb_file = f"obs_{self._obs_count:04d}.png"
            path = self.obs_dir / rgb_file
            H.save_png(path, rgb)
            sha = H.file_sha256(path)
        else:
            sha = hashlib.sha256(rgb.tobytes()).hexdigest().upper()
        if self.obs_dir is not None:
            with (self.obs_dir / "observation_provenance.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(episode_id=getattr(self, "_episode_id", None),
                    process_id=os.getpid(), reset=self._resets, sensor_id=id(sensor),
                    sensor_path=getattr(sensor, "prim_path", None),
                    capture_started=capture_started, capture_completed=time.perf_counter(),
                    reset_boundary=getattr(self, "_reset_acquisition_boundary", None),
                    capture_sim_time=H.sim_time(), buffer_shape=list(rgb.shape),
                    buffer_dtype=str(rgb.dtype), buffer_bytes=int(rgb.nbytes), rgb_file=rgb_file,
                    rgb_sha256=sha, sensor_native_timestamp=None,
                    source_limit="Host acquisition time; renderer does not expose native frame timestamp here")) + "\n")
        return Observation(
            rgb_file=rgb_file,
            rgb_shape=tuple(int(v) for v in rgb.shape),
            rgb_sha256=sha,
            camera_name=self._cfg["scene"]["camera"]["name"],
            capture_step=self._steps,
            capture_sim_time=H.sim_time(),
            modalities=tuple(self._cfg["scene"]["camera"].get("modalities", ["rgb"])),
            render_retries=int(extra),
        )

    def observe_oracle(self) -> OracleState:
        self._require_running()
        H = self._harness()
        payload: dict[str, Any] = {
            "robot": {
                "base": self._simple_pose(self._handles["robot"]),
                "joint_positions": H.tensor_to_numpy(
                    self._handles["robot"].get_joint_positions()
                ).tolist(),
                "control_enabled": bool(self._handles["robot"].control_enabled),
            },
            "objects": {
                name: self._simple_pose(self._handles[name])
                for name in self._cfg["scene"]["handles"]
            },
            "camera": self._simple_pose(self._handles["camera_sensor"]),
            "seed_status": self._seed_status,
            "interrupt": dict(self._interrupt),
            "last_event": self._events[-1] if self._events else None,
        }
        return OracleState(payload=payload, step=self._steps, sim_time=H.sim_time())

    def step(self, action: ActionCommand) -> None:
        self._require_running()
        import torch as th

        H = self._harness()
        robot = self._handles["robot"]
        if action.kind == "zero_action":
            H.step_env(self._env)
        elif action.kind == "controller_target":
            values = th.tensor(tuple(action.values), dtype=th.float32)
            if int(values.numel()) != int(robot.action_dim):
                raise AdapterError(
                    f"controller_target has {values.numel()} values, expected {robot.action_dim}"
                )
            H.step_env(self._env, values)
        elif action.kind == "arm_delta_root":
            if len(action.values) != 4:
                raise AdapterError("arm_delta_root expects (dx, dy, dz, gripper)")
            act = H.build_arm_action(robot, action.values[:3], action.values[3])
            H.step_env(self._env, act)
        else:
            raise AdapterError(f"unsupported action kind: {action.kind!r}")
        self._steps += 1

    def inject_event(self, event: InteractionEvent) -> None:
        self._require_running()
        applied = []
        teleport = event.payload.get("teleport") if isinstance(event.payload, Mapping) else None
        if teleport:
            H = self._harness()
            obj = H.find_object(self._env.scene, teleport["object"])
            H.place_object(obj, teleport["position"], teleport.get("orientation_xyzw"))
            applied.append(f"teleport:{teleport['object']}")
        record = event.to_dict()
        record["applied_effects"] = applied
        record["applied_at_step"] = self._steps
        record["applied_at_sim_time"] = float(self._harness().sim_time())
        self._events.append(record)
        self.log(
            f"[M3-B] event {event.event_id} ({event.event_type}) at step "
            f"{self._steps}; effects={applied or ['recorded_only']}"
        )

    def interrupt(self, reason: str) -> None:
        self._require_running()
        robot = self._handles["robot"]
        robot.control_enabled = False
        self._interrupt = {
            "requested": True,
            "reason": str(reason),
            "step": self._steps,
            "sim_time": float(self._harness().sim_time()),
            "mode": "controller_disable",
        }
        self.log(f"[M3-B] interrupt requested at step {self._steps}: {reason}")

    def get_sim_time(self) -> float:
        self._require_running()
        return float(self._harness().sim_time())

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            supports_reset="SUPPORTED",
            supports_rgb="SUPPORTED",
            supports_oracle_state="SUPPORTED",
            supports_event_injection="SUPPORTED",
            supports_interrupt="SUPPORTED",
            interrupt_mode=(
                "controller_disable: robot.control_enabled=False stops commanded "
                "motion (S3-A 5/5 INTERRUPTIBLE via velocity-threshold stop "
                "detection); it does not preempt the in-flight physics step"
            ),
            supports_sim_time="SUPPORTED",
            supports_clean_shutdown="SUPPORTED",
        )

    def shutdown(self) -> None:
        if not self._running:
            return
        import omnigibson as og

        og.shutdown()
        self._running = False
        self.log("[M3-B] adapter shut down (clean)")

    # -- extra status surface ---------------------------------------------

    def status(self) -> dict[str, Any]:
        return {
            "adapter": "OmniGibsonAdapter",
            "initialized": self._running,
            "boot_wall_s": self._boot_wall_s,
            "resets": self._resets,
            "steps": self._steps,
            "last_reset_wall_s": self._last_reset_wall_s,
            "obs_count": self._obs_count,
            "seed_status": self._seed_status,
            "interrupt": dict(self._interrupt),
            "n_events": len(self._events),
            "last_event_id": self._events[-1]["event_id"] if self._events else None,
            "capabilities": self.capabilities().as_dict(),
        }
