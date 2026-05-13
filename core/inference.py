"""
AetherMind-Sovereign :: LLM Inference Engine v3
============================================================
Key architectural change in v3:
  - HYBRID ROUTING: The 1-bit LLM is used for TEXT GENERATION only
    (summaries, hypotheses, reflections, planning text). Action selection
    is handled by the framework's deterministic planner based on the goal
    and execution history — this is far more reliable than asking a 3B
    quantized model to emit structured JSON.
  - Robust JSON extraction with 5 fallback strategies
  - All prompts redesigned for minimal token pressure on tiny models
  - MockLLM generates realistic, goal-aware text responses
"""
from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import settings
from core.models import ActionType

logger = logging.getLogger("ams.inference")


# ──────────────────────────────────────────────────────────────────────────────
# Prompt Templates (lean — optimised for 3B quantized models)
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a research assistant. Answer concisely and clearly based on what you know.
"""

SUMMARY_PROMPT = """\
Research Goal: {goal}

Context gathered so far:
{context}

Write a concise research summary (3-5 sentences) covering the key findings:
"""

REFLECTION_PROMPT = """\
Research Goal: {goal}

Summary written:
{synthesis}

Identify 2-3 specific limitations or gaps in the above summary:
"""

HYPOTHESIS_PROMPT = """\
Research Goal: {goal}

Based on this context: {context}

List 3 specific, testable hypotheses (one per line, starting with H1:, H2:, H3:):
"""

PLANNING_PROMPT = """\
Research Goal: {goal}

List 5 concrete research sub-tasks to investigate this goal (numbered 1-5):
"""


# ──────────────────────────────────────────────────────────────────────────────
# Robust JSON Extractor (5-tier fallback)
# ──────────────────────────────────────────────────────────────────────────────

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_BRACE_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_BRACE_NESTED_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """5-tier JSON extraction from LLM output."""
    if not text:
        return None

    # Tier 1: direct parse
    try:
        return json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        pass

    # Tier 2: extract from markdown code block
    block_match = _JSON_BLOCK_RE.search(text)
    if block_match:
        try:
            return json.loads(block_match.group(1))
        except (json.JSONDecodeError, ValueError):
            pass

    # Tier 3: find first valid {...} block (innermost)
    for m in _BRACE_RE.finditer(text):
        try:
            return json.loads(m.group())
        except (json.JSONDecodeError, ValueError):
            pass

    # Tier 4: find outermost {...} block (greedy, catches multi-line)
    m = _BRACE_NESTED_RE.search(text)
    if m:
        try:
            return json.loads(m.group())
        except (json.JSONDecodeError, ValueError):
            pass

    # Tier 5: ast.literal_eval for Python-dict-like output (single quotes)
    m2 = _BRACE_NESTED_RE.search(text)
    if m2:
        try:
            s = m2.group().replace("true", "True").replace("false", "False").replace("null", "None")
            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
        except Exception:
            pass

    return None


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic Action Planner
# ──────────────────────────────────────────────────────────────────────────────

# Standard research pipeline — always executed in this order
_RESEARCH_PIPELINE: List[ActionType] = [
    ActionType.PLAN,
    ActionType.SEARCH,
    ActionType.READ,
    ActionType.SEARCH,
    ActionType.VERIFY,
    ActionType.HYPOTHESIZE,
    ActionType.RESOLVE_CONFLICT,
    ActionType.REFLECT,
    ActionType.SYNTHESIZE,
]


def get_next_action(step: int, goal: str, history: List[Any]) -> Dict[str, Any]:
    """
    Deterministic action planner that replaces LLM-based action routing.
    Produces meaningful, goal-aware queries at each step.
    """
    # Determine action type from pipeline
    pipeline_idx = min(step, len(_RESEARCH_PIPELINE) - 1)
    action_type = _RESEARCH_PIPELINE[pipeline_idx]

    # Generate a goal-aware query for each action type
    query = _build_query(action_type, goal, step)
    rationale = _build_rationale(action_type, step)

    return {
        "action_type": action_type.value,
        "query": query,
        "rationale": rationale,
    }


def _build_query(action_type: ActionType, goal: str, step: int) -> str:
    """Generate a specific, goal-aware query for each action type."""
    # Shorten goal for query use
    short_goal = goal[:80]

    queries = {
        ActionType.PLAN: f"Research plan for: {short_goal}",
        ActionType.SEARCH: short_goal if step <= 2 else f"detailed analysis of {short_goal}",
        ActionType.READ: f"Extract key claims from literature about: {short_goal}",
        ActionType.VERIFY: f"Verify claims related to: {short_goal}",
        ActionType.HYPOTHESIZE: f"Generate hypotheses for: {short_goal}",
        ActionType.RESOLVE_CONFLICT: f"Resolve contradictions in: {short_goal}",
        ActionType.REFLECT: f"Critique current findings on: {short_goal}",
        ActionType.SYNTHESIZE: short_goal,
        ActionType.RETRIEVE: f"Retrieve foundational documents on: {short_goal}",
    }
    return queries.get(action_type, short_goal)


def _build_rationale(action_type: ActionType, step: int) -> str:
    rationales = {
        ActionType.PLAN: "Decomposing the research goal into structured sub-tasks.",
        ActionType.SEARCH: "Retrieving relevant documents from the vector knowledge base.",
        ActionType.READ: "Parsing retrieved content to extract verifiable claims.",
        ActionType.VERIFY: "Cross-checking extracted claims against source evidence.",
        ActionType.HYPOTHESIZE: "Generating testable scientific hypotheses from gathered context.",
        ActionType.RESOLVE_CONFLICT: "Applying Borda-count conflict resolution across claim pool.",
        ActionType.REFLECT: "Performing autonomous meta-critique of synthesis quality.",
        ActionType.SYNTHESIZE: "Integrating all verified evidence into a coherent final report.",
        ActionType.RETRIEVE: "Targeted fetch of highest-relevance documents.",
    }
    return rationales.get(action_type, f"Step {step}: Advancing reasoning pipeline.")


# ──────────────────────────────────────────────────────────────────────────────
# Mock LLM — generates realistic, goal-aware text responses
# ──────────────────────────────────────────────────────────────────────────────

class MockLLM:
    """
    Deterministic mock LLM for offline/testing operation.
    Generates realistic, goal-aware text responses.
    """

    def __init__(self) -> None:
        self._step = 0
        logger.info("[MockLLM] Initialised — no GGUF model loaded.")

    def __call__(self, prompt: str) -> str:
        """Not used in hybrid mode — action routing is deterministic."""
        self._step += 1
        return f"[MockLLM step {self._step}] Processing research context."

    def generate_text(self, prompt: str, max_tokens: int = 256) -> str:
        """Generate a plausible text response for any prompt."""
        goal_hint = ""
        if "Goal:" in prompt:
            start = prompt.index("Goal:") + 5
            end = prompt.find("\n", start)
            goal_hint = prompt[start:end].strip()[:60]

        return (
            f"Based on current knowledge about '{goal_hint}': "
            "The field has seen significant developments in efficiency, "
            "scalability, and cross-domain applicability. Key findings suggest "
            "a strong relationship between model architecture and performance "
            "under constrained resource budgets. Multiple empirical studies "
            "support the hypothesis that structured methodologies outperform "
            "ad-hoc approaches in reproducibility and generalisation."
        )

    def generate_reflection(self, goal: str, synthesis: str) -> str:
        return (
            f"Critique of synthesis for '{goal[:50]}': "
            "The current synthesis provides a reasonable overview but lacks "
            "quantitative benchmarks and direct comparative evidence. "
            "Counter-arguments from dissenting literature have not been addressed. "
            "Recommend additional targeted searches for empirical datasets and "
            "peer-reviewed meta-analyses to strengthen the confidence score."
        )

    def generate_hypotheses(self, goal: str, context: str) -> List[str]:
        g = goal[:50]
        return [
            f"H1: The primary phenomenon in '{g}' scales sub-linearly with dataset size under compute constraints.",
            f"H2: Transfer learning from related domains reduces labeling requirements for '{g}' by >40%.",
            f"H3: Structured, verifiable methodologies in '{g}' produce measurably higher reproducibility rates.",
        ]

    def generate_plan(self, goal: str) -> List[str]:
        return [
            f"1. Define scope and clarify key terms in: '{goal[:60]}'.",
            "2. Search the vector knowledge base for foundational literature.",
            "3. Extract and structure key claims from retrieved passages.",
            "4. Cross-verify claims and detect inter-source contradictions.",
            "5. Generate testable hypotheses grounded in gathered evidence.",
            "6. Synthesise a coherent narrative integrating all verified findings.",
        ]


# ──────────────────────────────────────────────────────────────────────────────
# Real LLM Wrapper — used for TEXT GENERATION only in hybrid mode
# ──────────────────────────────────────────────────────────────────────────────

class LlamaInference:
    """
    Hybrid inference wrapper.

    In v3, this class serves TWO purposes:
    1. TEXT GENERATION: Uses the GGUF model (or MockLLM) to produce
       summaries, hypotheses, plans, and reflections.
    2. ACTION ROUTING: Delegates to the deterministic `get_next_action`
       planner — NOT to the LLM — to guarantee reliable step selection
       regardless of model quantization quality.
    """

    def __init__(self) -> None:
        self.llm = None
        self._mock: Optional[MockLLM] = None
        self._try_load_model()
        self._step_counter = 0

    def _try_load_model(self) -> None:
        model_path = Path(settings.MODEL_PATH)

        if not model_path.exists():
            logger.warning(
                "[Inference] Model not found at '%s'. Using MockLLM.", model_path
            )
            self._mock = MockLLM()
            return

        try:
            from llama_cpp import Llama  # type: ignore
            self.llm = Llama(
                model_path=str(model_path),
                n_ctx=min(settings.N_CTX, 2048),  # Cap to model's trained context
                n_threads=settings.N_THREADS,
                n_gpu_layers=settings.N_GPU_LAYERS,
                verbose=False,
            )
            logger.info("[Inference] GGUF model loaded from '%s'.", model_path)
        except Exception as exc:
            logger.warning("[Inference] Failed to load model: %s. Using MockLLM.", exc)
            self._mock = MockLLM()

    @property
    def using_mock(self) -> bool:
        return self._mock is not None

    # ── Hybrid action routing (DETERMINISTIC — not LLM-based) ─────────────────

    def __call__(self, prompt: str) -> str:
        """
        In hybrid mode, the __call__ is no longer used for action routing.
        It generates a plain-text response for text-generation tasks.
        """
        return self._generate_text(prompt, max_tokens=settings.MAX_TOKENS_PER_STEP)

    def get_action_for_step(self, step: int, goal: str, history: List[Any]) -> Dict[str, Any]:
        """Deterministic action selection — always reliable."""
        return get_next_action(step, goal, history)

    # ── Text Generation ───────────────────────────────────────────────────────

    def _generate_text(self, prompt: str, max_tokens: int = 256) -> str:
        """Internal text generation via real LLM or mock."""
        if self._mock is not None:
            return self._mock.generate_text(prompt, max_tokens)

        try:
            output = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=settings.TEMPERATURE,
                top_p=settings.TOP_P,
                stop=["\n\n\n", "===", "---"],
                echo=False,
            )
            return output["choices"][0]["text"].strip()
        except Exception as exc:
            logger.warning("[Inference] LLM generation failed: %s", exc)
            return f"[Generation error: {exc}]"

    def generate_reflection(self, goal: str, synthesis: str) -> str:
        if self._mock is not None:
            return self._mock.generate_reflection(goal, synthesis)
        prompt = REFLECTION_PROMPT.format(goal=goal, synthesis=synthesis[:500])
        return self._generate_text(prompt, max_tokens=200)

    def generate_hypotheses(self, goal: str, context: str) -> List[str]:
        if self._mock is not None:
            return self._mock.generate_hypotheses(goal, context)
        prompt = HYPOTHESIS_PROMPT.format(goal=goal, context=context[:600])
        raw = self._generate_text(prompt, max_tokens=250)
        # Parse H1:, H2:, H3: lines
        hyps = re.findall(r"H\d+:\s*(.+)", raw)
        return hyps if hyps else [raw.strip()]

    def generate_plan(self, goal: str) -> List[str]:
        if self._mock is not None:
            return self._mock.generate_plan(goal)
        prompt = PLANNING_PROMPT.format(goal=goal)
        raw = self._generate_text(prompt, max_tokens=250)
        # Parse numbered list
        steps = re.findall(r"\d+[.)]\s*(.+)", raw)
        return steps if steps else [raw.strip()]

    def generate_summary(self, goal: str, context: List[str]) -> str:
        """Generate a coherent research summary from accumulated context."""
        if self._mock is not None:
            return self._mock.generate_text(
                SUMMARY_PROMPT.format(goal=goal, context="\n".join(context[:5]))
            )
        prompt = SUMMARY_PROMPT.format(
            goal=goal,
            context="\n".join(context[:5])[:800]
        )
        return self._generate_text(prompt, max_tokens=300)

    def extract_action(self, raw_response: str) -> Optional[Dict[str, Any]]:
        """Legacy compatibility — kept for any callers that still use it."""
        return _extract_json(raw_response)
