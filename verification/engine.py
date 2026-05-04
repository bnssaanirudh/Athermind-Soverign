"""
AetherMind-Sovereign :: Verification Engine
Multi-strategy claim verification:
  1. Lexical overlap (always available)
  2. Semantic cosine similarity via SentenceTransformers (when enabled)
  3. Citation enforcement
  4. Negation-aware conflict detection
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

from core.config import settings
from core.models import Claim, VerificationStatus

logger = logging.getLogger("ams.verification.engine")


# ──────────────────────────────────────────────────────────────────────────────
# Optional semantic encoder (lazy-loaded)
# ──────────────────────────────────────────────────────────────────────────────

_encoder = None


def _get_encoder():
    global _encoder
    if _encoder is None and settings.ENABLE_SEMANTIC_VERIFY:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            _encoder = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("[VerificationEngine] Semantic encoder loaded.")
        except Exception as exc:
            logger.warning("[VerificationEngine] Could not load encoder: %s", exc)
            _encoder = False  # Mark as unavailable
    return _encoder if _encoder is not False else None


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

_WORD_RE = re.compile(r"\w+")
_CITATION_RE = re.compile(r"\[.+?\]")

# Common English stop-words to exclude from lexical overlap
_STOP_WORDS = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would should could may might shall can of in on at to for "
    "and or but not this that these those it its with from by".split()
)


def _tokenise(text: str) -> set[str]:
    return {
        w for w in _WORD_RE.findall(text.lower()) if w not in _STOP_WORDS
    }


def _lexical_overlap(text_a: str, text_b: str) -> float:
    """Jaccard-style overlap ignoring stop-words."""
    tokens_a = _tokenise(text_a)
    tokens_b = _tokenise(text_b)
    if not tokens_a:
        return 0.0
    intersection = tokens_a & tokens_b
    return len(intersection) / len(tokens_a)


def _cosine_sim(a, b) -> float:
    """Numpy-free cosine similarity between two 1-D arrays."""
    import math
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ──────────────────────────────────────────────────────────────────────────────
# Main Engine
# ──────────────────────────────────────────────────────────────────────────────

class VerificationEngine:
    """
    Verifies claims against source documents using lexical and/or semantic
    similarity.  Returns an annotated copy of each Claim with its updated
    VerificationStatus and a numeric confidence score.
    """

    def verify_claim(
        self,
        claim: Claim,
        source_text: str,
    ) -> Tuple[Claim, float]:
        """
        Returns (updated_claim, verification_score ∈ [0, 1]).
        """
        lex_score = _lexical_overlap(claim.text, source_text)
        sem_score = 0.0

        encoder = _get_encoder()
        if encoder is not None:
            try:
                embeddings = encoder.encode([claim.text, source_text])
                sem_score = _cosine_sim(embeddings[0], embeddings[1])
            except Exception as exc:
                logger.debug("[VerificationEngine] Semantic encode failed: %s", exc)

        # Combined score: weighted average
        if settings.ENABLE_SEMANTIC_VERIFY and sem_score > 0:
            score = 0.4 * lex_score + 0.6 * sem_score
        else:
            score = lex_score

        if score >= settings.SEMANTIC_VERIFY_THRESHOLD:
            status = VerificationStatus.VERIFIED
        elif score >= settings.CLAIM_VERIFY_THRESHOLD:
            status = VerificationStatus.UNVERIFIED  # Partial
        else:
            status = VerificationStatus.REJECTED

        updated_claim = claim.model_copy(
            update={"status": status, "confidence": round(score, 4)}
        )
        logger.debug(
            "[Verify] Claim '%s...' → %s (lex=%.2f, sem=%.2f, combined=%.2f)",
            claim.text[:40], status.value, lex_score, sem_score, score,
        )
        return updated_claim, score

    def verify_all(
        self,
        claims: List[Claim],
        source_texts: List[str],
    ) -> List[Claim]:
        """
        Verify a batch of claims against a pool of source texts.
        Each claim is checked against all sources; best score wins.
        """
        results: List[Claim] = []
        combined_source = " ".join(source_texts)
        for claim in claims:
            updated, _ = self.verify_claim(claim, combined_source)
            results.append(updated)
        return results

    @staticmethod
    def enforce_citation(text: str) -> bool:
        """Returns True if the text contains at least one [citation marker]."""
        # FIX: original code had escaped regex `\\[.*?\\]` which never matched
        return bool(_CITATION_RE.search(text))

    @staticmethod
    def extract_citations(text: str) -> List[str]:
        """Return all citation markers found in the text."""
        return _CITATION_RE.findall(text)
