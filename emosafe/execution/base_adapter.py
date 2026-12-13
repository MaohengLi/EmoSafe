"""Abstract execution adapter (handoff.md section 10).

The interface is backend-independent: no simulator-specific type is
required or accepted here. Concrete adapters live in their own modules
and are the only place where a simulator API may be touched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

from .types import (
    ActionCommand,
    AdapterCapabilities,
    InteractionEvent,
    Observation,
    OracleState,
)


class AdapterError(RuntimeError):
    pass


class ExecutionAdapter(ABC):
    """Minimal adapter surface required by the execution infrastructure."""

    @abstractmethod
    def initialize(self) -> None:
        """Bring the backend up; must be idempotent-safe to call once."""

    @abstractmethod
    def reset(self, seed: str | int | None, scenario_config: Mapping[str, Any]) -> None:
        """Reset the episode. @seed may be None when the backend exposes none."""

    @abstractmethod
    def observe_agent(self) -> Observation:
        """Return the agent-visible observation only."""

    @abstractmethod
    def observe_oracle(self) -> OracleState:
        """Return oracle-side state on its own channel."""

    @abstractmethod
    def step(self, action: ActionCommand) -> None:
        """Advance one simulation step under @action."""

    @abstractmethod
    def inject_event(self, event: InteractionEvent) -> None:
        """Inject an engineering interaction event into the running episode."""

    @abstractmethod
    def interrupt(self, reason: str) -> None:
        """Request an interrupt of the ongoing action for @reason."""

    @abstractmethod
    def get_sim_time(self) -> float:
        """Current simulation time in seconds."""

    @abstractmethod
    def capabilities(self) -> AdapterCapabilities:
        """Truthful capability report; never overstate."""

    @abstractmethod
    def shutdown(self) -> None:
        """Clean shutdown of the backend."""
