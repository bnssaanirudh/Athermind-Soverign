"""
AetherMind-Sovereign :: LLM Inference Engine
Wraps llama-cpp-python for local GGUF model execution.
Provides a structured mock pipeline when no model is available,
enabling the full agent loop to operate without a GPU.

Enhancements over v1:
- Structured JSON extraction with regex fallback
- Proper stop-token handling (no broken "}" append hacks)
- Chain-of-thought rationale extraction
- Self-reflection prompt generator
- Hypothesis generation prompt
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from core.config import settings
from core.models import ActionType

logger = logging.getLogger("ams.inference")


# ──────────────────────────────────────────────────────────────────────────────
# Prompt Templates
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are AetherMind-Sovereign, a recursive autonomous research agent.
You reason step by step, verify claims, and synthesize knowledge from multiple sources.
You ALWAYS respond with valid JSON matching the schema provided.
Never hallucinate data; always cite your sources using [SourceID] notation.
"""

ACTION_PROMPT_TEMPLATE = """\
{system}

=== CURRENT TASK ===
Goal: {goal}

=== EXECUTION HISTORY (last {n_history} steps) ===
{history}

=== MEMORY CONTEXT ===
{memory}

=== AVAILABLE ACTIONS ===
{actions}

=== INSTRUCTION ===
Decide the SINGLE best next action. Respond ONLY with valid JSON:
{{
  "action_type": "<one of the available actions>",
  "query": "<specific query or argument>",
  "rationale": "<1-2 sentence chain-of-thought>"
}}
"""

REFLECTION_PROMPT_TEMPLATE = """\
{system}

=== TASK ===
{goal}

=== SYNTHESIS PRODUCED ===
{synthesis}

=== INSTRUCTION ===
Critically evaluate the synthesis above.
Identify any logical gaps, unsupported claims, or missing perspectives.
Respond with a short paragraph (max 150 words) of self-critique.
"""

HYPOTHESIS_PROMPT_TEMPLATE = """\
{system}

=== RESEARCH GOAL ===
{goal}

=== CONTEXT SO FAR ===
{context}

=== INSTRUCTION ===
Generate 3 testable scientific hypotheses relevant to the research goal.
Respond ONLY with valid JSON:
{{
  "hypotheses": ["<hypothesis 1>", "<hypothesis 2>", "<hypothesis 3>"]
}}
"""

PLANNING_PROMPT_TEMPLATE = """\
{system}

=== RESEARCH GOAL ===
{goal}

=== INSTRUCTION ===
Decompose the research goal into an ordered list of 4-6 atomic sub-tasks.
Respond ONLY with valid JSON:
{{
  "plan": ["<step 1>", "<step 2>", ...]
}}
"""


# ──────────────────────────────────────────────────────────────────────────────
# JSON Extraction Helper
# ──────────────────────────────────────────────────────────────────────────────

_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Try to extract the first valid JSON object from raw LLM text.
    Handles common cases where the model wraps JSON in markdown code fences.
    """
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: grab first {...} block
    match = _JSON_RE.search(text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Mock LLM (no model required)
# ──────────────────────────────────────────────────────────────────────────────

_MOCK_SEQUENCE = [
    ActionType.PLAN,
    ActionType.SEARCH,
    ActionType.READ,
    ActionType.VERIFY,
    ActionType.HYPOTHESIZE,
    ActionType.RESOLVE_CONFLICT,
    ActionType.REFLECT,
    ActionType.SYNTHESIZE,
]

_MOCK_RATIONALES = {
    ActionType.PLAN: "Breaking the goal into tractable sub-tasks first.",
    ActionType.SEARCH: "Retrieving relevant documents from the vector knowledge base.",
    ActionType.READ: "Parsing retrieved content to extract key claims.",
    ActionType.VERIFY: "Cross-checking claims against source passages.",
    ActionType.HYPOTHESIZE: "Generating testable hypotheses for experimental validation.",
    ActionType.RESOLVE_CONFLICT: "Resolving contradictions identified between sources.",
    ActionType.REFLECT: "Performing a meta-critique of the synthesis so far.",
    ActionType.SYNTHESIZE: "Integrating all evidence into a coherent final report.",
}


class MockLLM:
    """
    Deterministic mock LLM that cycles through a realistic action sequence.
    Enables full end-to-end testing without any local model.
    """

    def __init__(self) -> None:
        self._step = 0
        logger.info("[MockLLM] Initialised — no GGUF model loaded.")

    def __call__(self, prompt: str) -> str:
        action_type = _MOCK_SEQUENCE[self._step % len(_MOCK_SEQUENCE)]
        self._step += 1
        return json.dumps({
            "action_type": action_type.value,
            "query": "Autonomous reasoning over the provided research objective.",
            "rationale": _MOCK_RATIONALES[action_type],
        })

    def generate_reflection(self, goal: str, synthesis: str) -> str:
        return (
            "The synthesis adequately covers core themes. However, it lacks "
            "quantitative evidence and does not address counter-arguments from "
            "recent literature. A follow-up SEARCH targeting empirical datasets "
            "is recommended to strengthen the conclusions."
        )

    def generate_hypotheses(self, goal: str, context: str) -> list[str]:
        return [
            f"H1: The phenomenon described in '{goal[:40]}...' scales sub-linearly "
            "with dataset size under constrained compute.",
            "H2: Cross-lingual transfer learning significantly reduces annotation "
            "requirements for low-resource reasoning tasks.",
            "H3: Quantised 1-bit models exhibit emergent reasoning capabilities "
            "comparable to 4-bit counterparts on structured QA benchmarks.",
        ]

    def generate_plan(self, goal: str) -> list[str]:
        return [
            f"1. Define scope and clarify ambiguities in: '{goal[:50]}'.",
            "2. Search the vector knowledge base for foundational documents.",
            "3. Extract and structure key claims from retrieved passages.",
            "4. Verify claims and detect inter-source conflicts.",
            "5. Synthesise a coherent narrative integrating all evidence.",
            "6. Perform self-reflection and flag low-confidence findings.",
        ]


# ──────────────────────────────────────────────────────────────────────────────
# Real LLM Wrapper
# ──────────────────────────────────────────────────────────────────────────────

class LlamaInference:
    """
    Production inference wrapper for llama-cpp-python (GGUF / 1-bit BitNet).

    Falls back to MockLLM automatically when:
    - llama_cpp is not installed
    - The model path does not exist
    - Model loading raises any exception
    """

    def __init__(self) -> None:
        self.llm = None
        self._mock: Optional[MockLLM] = None
        self._try_load_model()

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
                n_ctx=settings.N_CTX,
                n_threads=settings.N_THREADS,
                n_gpu_layers=settings.N_GPU_LAYERS,
                verbose=False,
            )
            logger.info("[Inference] ✅ GGUF model loaded from '%s'.", model_path)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "[Inference] Failed to load model: %s. Using MockLLM.", exc
            )
            self._mock = MockLLM()

    @property
    def using_mock(self) -> bool:
        return self._mock is not None

    # ── Action Decision ───────────────────────────────────────────────────────

    def __call__(self, prompt: str) -> str:
        """Generate the next action JSON given a formatted prompt."""
        if self._mock is not None:
            return self._mock(prompt)

        output = self.llm(
            prompt,
            max_tokens=settings.MAX_TOKENS_PER_STEP,
            temperature=settings.TEMPERATURE,
            top_p=settings.TOP_P,
            stop=["```", "\n\n\n"],
            echo=False,
        )
        raw = output["choices"][0]["text"].strip()
        logger.debug("[Inference] Raw LLM output: %s", raw[:200])
        return raw

    # ── Specialised Generators ────────────────────────────────────────────────

    def generate_reflection(self, goal: str, synthesis: str) -> str:
        if self._mock is not None:
            return self._mock.generate_reflection(goal, synthesis)

        prompt = REFLECTION_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT, goal=goal, synthesis=synthesis
        )
        output = self.llm(
            prompt,
            max_tokens=256,
            temperature=0.4,
            stop=["\n\n"],
            echo=False,
        )
        return output["choices"][0]["text"].strip()

    def generate_hypotheses(self, goal: str, context: str) -> list[str]:
        if self._mock is not None:
            return self._mock.generate_hypotheses(goal, context)

        prompt = HYPOTHESIS_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT, goal=goal, context=context[:1000]
        )
        output = self.llm(
            prompt,
            max_tokens=256,
            temperature=0.6,
            stop=["```"],
            echo=False,
        )
        raw = output["choices"][0]["text"].strip()
        parsed = _extract_json(raw)
        if parsed and "hypotheses" in parsed:
            return parsed["hypotheses"]
        return [raw]

    def generate_plan(self, goal: str) -> list[str]:
        if self._mock is not None:
            return self._mock.generate_plan(goal)

        prompt = PLANNING_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT, goal=goal
        )
        output = self.llm(
            prompt,
            max_tokens=256,
            temperature=0.2,
            stop=["```"],
            echo=False,
        )
        raw = output["choices"][0]["text"].strip()
        parsed = _extract_json(raw)
        if parsed and "plan" in parsed:
            return parsed["plan"]
        return [raw]

    def extract_action(self, raw_response: str) -> Optional[Dict[str, Any]]:
        """Parse the raw LLM text into an action dict."""
        return _extract_json(raw_response)
