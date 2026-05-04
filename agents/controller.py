"""
AetherMind-Sovereign :: Recursive Large Action Model (LAM) Controller
The heart of the framework — orchestrates the full reasoning loop.

Architecture:
  1. PLAN phase     — decompose goal into sub-tasks
  2. ACT loop       — LLM selects action; Watchdog validates; Executor runs
  3. REFLECT phase  — self-critique the synthesis
  4. FINALIZE       — package SynthesisReport, graph stats, provenance chain

Key improvements over v1:
- Uses ActionType enum everywhere (no raw strings)
- Extracts claims from READ results automatically
- Passes claims & memory to executor context
- Self-reflection integrated as a dedicated phase
- Hypothesis generation during HYPOTHESIZE step
- Proper elapsed-time tracking
- Streaming step callback for live UI updates
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from core.inference import LlamaInference, _extract_json
from core.models import (
    Action, ActionType, AgentState, Claim, SynthesisReport, VerificationStatus,
)
from core.watchdog import SovereignWatchdog, WatchdogViolation
from agents.actions import ActionExecutor

logger = logging.getLogger("ams.agents.controller")


# Default fallback action when the LLM returns invalid JSON
_FALLBACK_ACTION: Dict[str, Any] = {
    "action_type": ActionType.SEARCH.value,
    "query": "general information retrieval",
    "rationale": "Fallback: LLM output was unparseable.",
}


class RecursiveLAM:
    """
    Recursive Large Action Model.

    Attributes
    ----------
    llm          : LlamaInference   — the inference backend (real or mock)
    executor     : ActionExecutor   — routes and runs actions
    watchdog     : SovereignWatchdog — validates actions before execution
    max_steps    : int              — hard cap on reasoning steps
    step_callback: optional callable(step_info: dict) for streaming UI updates
    """

    def __init__(
        self,
        llm: LlamaInference,
        max_steps: int = 8,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.llm = llm
        self.executor = ActionExecutor()
        self.watchdog = SovereignWatchdog()
        self.max_steps = max_steps
        self.step_callback = step_callback

    # ── Core Step ─────────────────────────────────────────────────────────────

    def step(self, state: AgentState) -> AgentState:
        """Execute one reasoning step; return the evolved state."""
        if state.is_resolved or state.current_step >= self.max_steps:
            return state

        # ── Build prompt ──────────────────────────────────────────────────────
        history_summary = "\n".join(
            f"  [{i+1}] {a.action_type.value}: {a.query[:80]}"
            for i, a in enumerate(state.history[-4:])  # last 4 steps
        ) or "  (none)"

        memory_summary = "\n".join(
            f"  - {m[:100]}" for m in state.memory_context[-4:]
        ) or "  (empty)"

        actions_str = ", ".join(self.watchdog.allowed_action_types())

        from core.inference import ACTION_PROMPT_TEMPLATE, SYSTEM_PROMPT
        prompt = ACTION_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            goal=state.goal,
            n_history=len(state.history),
            history=history_summary,
            memory=memory_summary,
            actions=actions_str,
        )

        # ── LLM call ──────────────────────────────────────────────────────────
        raw_response = self.llm(prompt)
        action_dict = _extract_json(raw_response) or _FALLBACK_ACTION

        # ── Watchdog validation ───────────────────────────────────────────────
        try:
            action: Action = self.watchdog.validate_action(action_dict)
        except WatchdogViolation as exc:
            logger.warning("[LAM] Watchdog blocked: %s", exc)
            state.error_log.append(str(exc))
            state.current_step += 1
            return state

        # ── Execute ───────────────────────────────────────────────────────────
        exec_ctx: Dict[str, Any] = {
            "claims": state.claims,
            "memory_context": state.memory_context,
            "last_synthesis": state.memory_context[-1] if state.memory_context else "",
        }
        result = self.executor.execute(action, exec_ctx)

        # ── State update ──────────────────────────────────────────────────────
        state.history.append(action)
        state.memory_context.append(result.get("summary", ""))

        # Accumulate claims from READ results
        if action.action_type == ActionType.READ:
            raw_claim = result.get("claim")
            if raw_claim:
                try:
                    state.claims.append(Claim(**raw_claim))
                except Exception:
                    pass

        # Accumulate hypotheses
        if action.action_type == ActionType.HYPOTHESIZE:
            state.hypotheses.extend(result.get("hypotheses", []))

        # Accumulate plan
        if action.action_type == ActionType.PLAN:
            state.plan_steps = result.get("plan", [])

        # Self-reflection
        if action.action_type == ActionType.REFLECT:
            state.self_reflection = result.get("reflection", "")

        # Terminal condition
        if action.action_type == ActionType.SYNTHESIZE:
            state = self._finalize(state, result)

        state.current_step += 1

        # ── Streaming callback ────────────────────────────────────────────────
        if self.step_callback:
            self.step_callback({
                "step": state.current_step,
                "action_type": action.action_type.value,
                "query": action.query,
                "rationale": action.rationale,
                "result_summary": result.get("summary", ""),
                "is_resolved": state.is_resolved,
            })

        logger.info(
            "[LAM] Step %d/%d: %s — '%s'",
            state.current_step, self.max_steps,
            action.action_type.value, action.query[:60],
        )
        return state

    # ── Full Run ──────────────────────────────────────────────────────────────

    def run(self, goal: str) -> AgentState:
        """
        Execute the full recursive reasoning loop for the given goal.
        Returns the final AgentState with a SynthesisReport attached.
        """
        state = AgentState(
            goal=goal,
            current_step=0,
            memory_context=[],
            claims=[],
            is_resolved=False,
            history=[],
            started_at=datetime.utcnow(),
        )

        logger.info("[LAM] 🚀 Starting reasoning loop | goal='%s'", goal[:80])

        while not state.is_resolved and state.current_step < self.max_steps:
            state = self.step(state)

        # If we hit the step cap without SYNTHESIZE, force a synthesis
        if not state.is_resolved:
            logger.warning("[LAM] Step cap reached (%d). Forcing synthesis.", self.max_steps)
            forced_action = Action(
                action_type=ActionType.SYNTHESIZE,
                query=goal,
                rationale="Forced synthesis at step cap.",
            )
            result = self.executor.execute(
                forced_action,
                {"claims": state.claims, "memory_context": state.memory_context},
            )
            state = self._finalize(state, result)

        state.total_latency_ms = state.elapsed_ms()
        logger.info(
            "[LAM] ✅ Completed in %d steps (%.0f ms).",
            state.current_step, state.total_latency_ms,
        )
        return state

    # ── Internal ──────────────────────────────────────────────────────────────

    def _finalize(self, state: AgentState, synth_result: Dict[str, Any]) -> AgentState:
        """Build the SynthesisReport and mark state as resolved."""
        verified = [c for c in state.claims if c.status == VerificationStatus.VERIFIED]
        disputed = [c for c in state.claims if c.status == VerificationStatus.DISPUTED]

        state.synthesis_report = SynthesisReport(
            title=f"AMS Report: {state.goal[:60]}",
            summary=synth_result.get("summary", "No summary generated."),
            key_findings=synth_result.get("key_findings", []),
            verified_claims=verified,
            disputed_claims=disputed,
            sources_used=list({c.source_id for c in state.claims}),
            confidence_score=synth_result.get("confidence", 0.5),
        )
        state.is_resolved = True
        state.completed_at = datetime.utcnow()

        # Optional: self-reflection pass
        if state.self_reflection is None:
            try:
                state.self_reflection = self.llm.generate_reflection(
                    state.goal, state.synthesis_report.summary
                )
            except Exception as exc:
                logger.debug("[LAM] Reflection skipped: %s", exc)

        return state
