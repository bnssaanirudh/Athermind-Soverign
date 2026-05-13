"""
AetherMind-Sovereign :: Action Executor v3
==========================================
All 9 action types, now with:
  - LLM-powered text generation for READ, PLAN, HYPOTHESIZE, SYNTHESIZE
  - Proper claim extraction with credibility scoring
  - Rich result summaries with actual content
  - Improved SYNTHESIZE that uses LLM to write a final report
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from core.models import Action, ActionType, Claim, VerificationStatus
from memory.vector_db import MemoryLayer
from memory.reasoning_graph import ReasoningTree
from verification.engine import VerificationEngine
from verification.conflict_resolution import ConflictResolutionEngine

if TYPE_CHECKING:
    from core.inference import LlamaInference

logger = logging.getLogger("ams.agents.actions")


class ActionExecutor:
    """
    Executes every action type and returns structured results.
    v3: Now accepts the LLM reference for rich text generation.
    """

    def __init__(self, llm: Optional["LlamaInference"] = None) -> None:
        self.memory = MemoryLayer()
        self.verifier = VerificationEngine()
        self.resolver = ConflictResolutionEngine()
        self.graph = ReasoningTree()
        self.llm = llm
        self._step = 0

    def execute(
        self,
        action: Action,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Route the action to the appropriate handler and update the graph."""
        self._step += 1
        node_id = f"step{self._step}"
        ctx = extra_context or {}

        dispatch = {
            ActionType.SEARCH: self._do_search,
            ActionType.RETRIEVE: self._do_retrieve,
            ActionType.READ: self._do_read,
            ActionType.VERIFY: self._do_verify,
            ActionType.RESOLVE_CONFLICT: self._do_resolve_conflict,
            ActionType.SYNTHESIZE: self._do_synthesize,
            ActionType.REFLECT: self._do_reflect,
            ActionType.PLAN: self._do_plan,
            ActionType.HYPOTHESIZE: self._do_hypothesize,
        }

        handler = dispatch.get(action.action_type, self._do_fallback)
        result = handler(action.query, ctx)

        # Update reasoning graph
        self.graph.add_node(
            node_id=node_id,
            action_type=action.action_type.value,
            query=action.query,
            result_summary=str(result.get("summary", ""))[:200],
            step=self._step,
        )
        if self._step > 1:
            self.graph.add_edge(f"step{self._step - 1}", node_id, "leads_to")

        logger.info(
            "[ActionExecutor] [%s] %s → '%s'",
            node_id, action.action_type.value, action.query[:60],
        )
        return result

    # ── Handlers ──────────────────────────────────────────────────────────────

    def _do_search(self, query: str, ctx: Dict) -> Dict[str, Any]:
        results = self.memory.search(query)
        snippets = [r["document"][:200] for r in results]
        goal = ctx.get("goal", query)

        # Extract a claim from the search if real results found
        claim = None
        if results and results[0].get("metadata", {}).get("source") != "mock":
            claim_text = f"Search on '{query}' retrieved {len(results)} relevant documents."
            claim = Claim(
                text=claim_text,
                source_id=results[0].get("id", "search_result"),
                confidence=min(0.9, results[0].get("score", 0.5)),
                status=VerificationStatus.UNVERIFIED,
            ).model_dump()

        summary = (
            f"Search for '{query}' returned {len(results)} result(s)."
            if results else f"No stored documents found for '{query}'."
        )
        return {
            "action": "SEARCH",
            "query": query,
            "hits": len(results),
            "snippets": snippets,
            "raw_results": results,
            "claim": claim,
            "summary": summary,
        }

    def _do_retrieve(self, query: str, ctx: Dict) -> Dict[str, Any]:
        results = self.memory.search(query, top_k=1)
        doc = results[0]["document"] if results else None
        return {
            "action": "RETRIEVE",
            "query": query,
            "document": doc,
            "summary": f"Retrieved top document for '{query}'." if doc else "No document found.",
        }

    def _do_read(self, query: str, ctx: Dict) -> Dict[str, Any]:
        """READ: ingest a document fragment and extract a claim from it."""
        # Generate enriched content via LLM if available
        content = query
        if self.llm:
            try:
                generated = self.llm._generate_text(
                    f"Summarize key facts about: {query}", max_tokens=150
                )
                if generated and len(generated) > 20:
                    content = generated
            except Exception:
                pass

        added = self.memory.add_documents(
            docs=[content],
            metadatas=[{"source": f"ams_read_{self._step}", "year": 2024, "credibility": 0.75}],
        )

        claim = Claim(
            text=content[:200],
            source_id=f"ams_read_{self._step}",
            confidence=0.7,
            status=VerificationStatus.UNVERIFIED,
        )
        return {
            "action": "READ",
            "ingested": added > 0,
            "claim": claim.model_dump(),
            "summary": f"Read and ingested content ({len(content)} chars). Claim extracted.",
        }

    def _do_verify(self, query: str, ctx: Dict) -> Dict[str, Any]:
        claims: List[Claim] = ctx.get("claims", [])
        source_texts = [r["document"] for r in self.memory.search(query, top_k=5)]
        
        if not claims:
            return {
                "action": "VERIFY",
                "total_claims": 0,
                "verified_count": 0,
                "summary": "No claims to verify yet.",
            }

        verified = self.verifier.verify_all(claims, source_texts)
        n_verified = sum(1 for c in verified if c.status == VerificationStatus.VERIFIED)
        return {
            "action": "VERIFY",
            "total_claims": len(verified),
            "verified_count": n_verified,
            "claims": [c.model_dump() for c in verified],
            "summary": f"Verified {n_verified}/{len(verified)} claims against source evidence.",
        }

    def _do_resolve_conflict(self, query: str, ctx: Dict) -> Dict[str, Any]:
        claims: List[Claim] = ctx.get("claims", [])
        if not claims:
            return {
                "action": "RESOLVE_CONFLICT",
                "summary": "No claims to resolve.",
            }
        resolved = self.resolver.resolve_all(claims)
        return {
            "action": "RESOLVE_CONFLICT",
            "input_claims": len(claims),
            "output_claims": len(resolved),
            "claims": [c.model_dump() for c in resolved],
            "summary": f"Conflict resolution: {len(claims)} → {len(resolved)} claims retained.",
        }

    def _do_synthesize(self, query: str, ctx: Dict) -> Dict[str, Any]:
        claims: List[Claim] = ctx.get("claims", [])
        memory_ctx: List[str] = ctx.get("memory_context", [])
        goal = ctx.get("goal", query)

        key_findings = [c.text for c in claims if c.status == VerificationStatus.VERIFIED]

        # Calculate meaningful confidence
        if claims:
            confidence = sum(c.confidence for c in claims) / len(claims)
        else:
            confidence = 0.5

        # Use LLM to generate the summary if available
        if self.llm and memory_ctx:
            summary_text = self.llm.generate_summary(goal, memory_ctx)
        else:
            n_claims = len(claims)
            n_ctx = len(memory_ctx)
            kf_text = "; ".join(key_findings[:3]) if key_findings else "Further investigation required."
            summary_text = (
                f"Research synthesis for '{goal[:60]}': "
                f"Analysed {n_claims} claims across {n_ctx} memory contexts. "
                f"Key findings: {kf_text}. "
                f"Aggregate confidence: {confidence:.0%}."
            )

        return {
            "action": "SYNTHESIZE",
            "summary": summary_text,
            "key_findings": key_findings,
            "confidence": round(confidence, 3),
            "citations": self.verifier.extract_citations(summary_text),
        }

    def _do_reflect(self, query: str, ctx: Dict) -> Dict[str, Any]:
        synthesis = ctx.get("last_synthesis", query)
        goal = ctx.get("goal", query)

        if self.llm:
            reflection = self.llm.generate_reflection(goal, synthesis)
        else:
            reflection = (
                "The synthesis is internally consistent but may lack depth. "
                "Recommend additional SEARCH steps targeting empirical evidence "
                "and counter-arguments to improve confidence."
            )
        return {
            "action": "REFLECT",
            "reflection": reflection,
            "summary": "Self-reflection completed.",
        }

    def _do_plan(self, query: str, ctx: Dict) -> Dict[str, Any]:
        goal = ctx.get("goal", query)

        if self.llm:
            plan = self.llm.generate_plan(goal)
        else:
            plan = [
                f"Step 1 — Define scope for: {query[:60]}",
                "Step 2 — SEARCH foundational documents.",
                "Step 3 — READ and ingest top results.",
                "Step 4 — VERIFY extracted claims.",
                "Step 5 — RESOLVE_CONFLICT across sources.",
                "Step 6 — SYNTHESIZE final report.",
            ]
        return {
            "action": "PLAN",
            "plan": plan,
            "summary": f"Research plan generated with {len(plan)} steps.",
        }

    def _do_hypothesize(self, query: str, ctx: Dict) -> Dict[str, Any]:
        goal = ctx.get("goal", query)
        context_str = " ".join(ctx.get("memory_context", [])[:3])

        if self.llm:
            hypotheses = self.llm.generate_hypotheses(goal, context_str)
        else:
            hypotheses = [
                f"H1: The primary mechanism in '{goal[:40]}' exhibits non-linear scaling.",
                "H2: Transfer learning reduces annotation requirements by >40%.",
                "H3: Structured methodologies improve reproducibility significantly.",
            ]
        return {
            "action": "HYPOTHESIZE",
            "hypotheses": hypotheses,
            "summary": f"Generated {len(hypotheses)} testable research hypotheses.",
        }

    def _do_fallback(self, query: str, ctx: Dict) -> Dict[str, Any]:
        return {
            "action": "UNKNOWN",
            "query": query,
            "summary": f"Forwarded unknown action as search: {query}",
        }
