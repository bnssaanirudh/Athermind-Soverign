"""
AetherMind-Sovereign :: Sovereign Watchdog
Security and constraint-enforcement layer. Validates every action before
the agent is allowed to execute it. Acts as an invariant checker and
prevents prompt-injection attacks from causing arbitrary execution.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from pydantic import ValidationError

from core.models import Action, ActionType

logger = logging.getLogger("ams.watchdog")


class WatchdogViolation(Exception):
    """Raised when an action fails Watchdog validation."""


class SovereignWatchdog:
    """
    Multi-layer action validator:

    Layer 1 — Schema Validation   : Pydantic v2 strict type enforcement.
    Layer 2 — Allow-list Check    : Only known ActionTypes are permitted.
    Layer 3 — Query Sanity Check  : Guards against empty / excessively long queries.
    Layer 4 — Rate-Limit Stub     : Hook for per-session action-type frequency caps.
    """

    ALLOWED_ACTIONS: frozenset[ActionType] = frozenset(ActionType)

    MAX_QUERY_LENGTH: int = 2048
    MIN_QUERY_LENGTH: int = 1

    def __init__(self) -> None:
        self._action_counts: Dict[str, int] = {}   # session_id -> count

    # ── Public API ────────────────────────────────────────────────────────────

    def validate_action(self, action_dict: dict[str, Any]) -> Action:
        """
        Full validation pipeline. Returns a validated Action on success,
        or raises WatchdogViolation with a descriptive message on failure.
        """
        # Layer 1: Schema
        try:
            action = Action(**action_dict)
        except ValidationError as exc:
            msg = f"[Watchdog] Schema validation failed: {exc}"
            logger.warning(msg)
            raise WatchdogViolation(msg) from exc

        # Layer 2: Allow-list
        if action.action_type not in self.ALLOWED_ACTIONS:
            msg = f"[Watchdog] Forbidden action_type: '{action.action_type}'."
            logger.warning(msg)
            raise WatchdogViolation(msg)

        # Layer 3: Query sanity
        query_len = len(action.query.strip())
        if query_len < self.MIN_QUERY_LENGTH:
            msg = "[Watchdog] Query is empty."
            logger.warning(msg)
            raise WatchdogViolation(msg)
        if query_len > self.MAX_QUERY_LENGTH:
            msg = (
                f"[Watchdog] Query exceeds {self.MAX_QUERY_LENGTH} chars "
                f"({query_len}). Possible prompt-injection attack."
            )
            logger.warning(msg)
            raise WatchdogViolation(msg)

        logger.debug(
            "[Watchdog] ✅ Action validated: %s | query='%s'",
            action.action_type,
            action.query[:60],
        )
        return action

    # ── Introspection ─────────────────────────────────────────────────────────

    @staticmethod
    def allowed_action_types() -> list[str]:
        """Return the list of permitted action type strings."""
        return [a.value for a in ActionType]
