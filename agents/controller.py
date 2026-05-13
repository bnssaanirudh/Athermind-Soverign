"""
AetherMind-Sovereign :: Recursive Large Action Model (LAM) Controller v3
=========================================================================
Architectural change in v3:
  - Uses DETERMINISTIC action planner (inference.get_next_action) instead of
    LLM-based JSON action selection, which was unreliable for tiny quantized models.
  - LLM is now used ONLY for rich text generation: summaries, plans,
    hypotheses, and reflections.
  - Streaming callback updated with richer payload.
  - Claims are now extracted from SEARCH + READ results, not just READ.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from core.inference import LlamaInference
from core.models import (
    Action, ActionType, AgentState, Claim, SynthesisReport, VerificationStatus,
)
from core.watchdog import SovereignWatchdog, WatchdogViolation
from agents.actions import ActionExecutor

logger = logging.getLogger("ams.agents.controller")


class RecursiveLAM:
    """
    Recursive Large Action Model v3.

    Key change: Action selection is now deterministic (pipeline-based),
    while the LLM handles all text generation tasks. This guarantees
    reliable multi-step reasoning regardless of model quantization quality.
    """

    def __init__(
        self,
        llm: LlamaInference,
        max_steps: int = 8,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.llm = llm
        self.executor = ActionExecutor(llm=llm)
        self.watchdog = SovereignWatchdog()
        self.max_steps = max_steps
        self.step_callback = step_callback

    def step(self, state: AgentState) -> AgentState:
        """Execute one deterministic reasoning step."""
        if state.is_resolved or state.current_step >= self.max_steps:
            return state

        # ── Deterministic action selection ───────────────────────────────────
        action_dict = self.llm.get_action_for_step(
            step=state.current_step,
            goal=state.goal,
            history=state.history,
        )

        # ── Watchdog validation ──────────────────────────────────────────────
        try:
            action: Action = self.watchdog.validate_action(action_dict)
        except WatchdogViolation as exc:
            logger.warning("[LAM] Watchdog blocked: %s", exc)
            state.error_log.append(str(exc))
            state.current_step += 1
            return state

        # ── Execute ──────────────────────────────────────────────────────────
        exec_ctx: Dict[str, Any] = {
            "claims": state.claims,
            "memory_context": state.memory_context,
            "last_synthesis": state.memory_context[-1] if state.memory_context else "",
            "goal": state.goal,
        }
        result = self.executor.execute(action, exec_ctx)

        # ── State update ─────────────────────────────────────────────────────
        state.history.append(action)
        summary = result.get("summary", "")
        if summary:
            state.memory_context.append(summary)

        # Accumulate claims from READ and SEARCH results
        if action.action_type in (ActionType.READ, ActionType.SEARCH):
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
                "rationale": action.rationale or "",
                "result_summary": summary,
                "is_resolved": state.is_resolved,
                "n_claims": len(state.claims),
                "n_hypotheses": len(state.hypotheses),
            })

        logger.info(
            "[LAM] Step %d/%d: %s — '%s'",
            state.current_step, self.max_steps,
            action.action_type.value, action.query[:60],
        )
        return state

    def run(self, goal: str) -> AgentState:
        """Execute the full recursive reasoning loop for the given goal."""
        state = AgentState(
            goal=goal,
            current_step=0,
            memory_context=[],
            claims=[],
            is_resolved=False,
            history=[],
            started_at=datetime.utcnow(),
        )

        logger.info("[LAM] Starting reasoning loop | goal='%s'", goal[:80])

        while not state.is_resolved and state.current_step < self.max_steps:
            state = self.step(state)

        # If we hit the step cap without SYNTHESIZE, force a synthesis
        if not state.is_resolved:
            logger.info("[LAM] Step cap reached (%d). Forcing synthesis.", self.max_steps)
            forced_action = Action(
                action_type=ActionType.SYNTHESIZE,
                query=goal,
                rationale="Forced synthesis at step cap.",
            )
            result = self.executor.execute(
                forced_action,
                {"claims": state.claims, "memory_context": state.memory_context, "goal": goal},
            )
            state = self._finalize(state, result)

        state.total_latency_ms = state.elapsed_ms()
        logger.info(
            "[LAM] Completed in %d steps (%.0f ms).",
            state.current_step, state.total_latency_ms,
        )
        return state

    def _finalize(self, state: AgentState, synth_result: Dict[str, Any]) -> AgentState:
        """Build the SynthesisReport and mark state as resolved."""
        verified = [c for c in state.claims if c.status == VerificationStatus.VERIFIED]
        disputed = [c for c in state.claims if c.status == VerificationStatus.DISPUTED]

        # Compute a more meaningful confidence score
        if state.claims:
            confidence = sum(c.confidence for c in state.claims) / len(state.claims)
            # Boost if we have verified claims
            verified_ratio = len(verified) / len(state.claims) if state.claims else 0
            confidence = min(0.95, confidence * 0.5 + verified_ratio * 0.5)
        else:
            confidence = synth_result.get("confidence", 0.5)

        # Get a proper LLM-generated summary
        llm_summary = ""
        if state.memory_context:
            llm_summary = self.llm.generate_summary(state.goal, state.memory_context)

        summary = llm_summary or synth_result.get("summary", "No summary generated.")

        state.synthesis_report = SynthesisReport(
            title=f"AMS Research Report: {state.goal[:60]}",
            summary=summary,
            key_findings=synth_result.get("key_findings", []),
            verified_claims=verified,
            disputed_claims=disputed,
            sources_used=list({c.source_id for c in state.claims}),
            confidence_score=round(confidence, 3),
        )
        state.is_resolved = True
        state.completed_at = datetime.utcnow()

        # Self-reflection pass (if not already done)
        if not state.self_reflection:
            try:
                state.self_reflection = self.llm.generate_reflection(
                    state.goal, state.synthesis_report.summary
                )
            except Exception as exc:
                logger.debug("[LAM] Reflection skipped: %s", exc)

        # Generate hypotheses if none were produced
        if not state.hypotheses:
            try:
                context_str = " ".join(state.memory_context[:3])
                state.hypotheses = self.llm.generate_hypotheses(state.goal, context_str)
            except Exception as exc:
                logger.debug("[LAM] Hypothesis generation skipped: %s", exc)

        return state
