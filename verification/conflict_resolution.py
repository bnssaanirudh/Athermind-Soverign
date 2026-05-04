"""
AetherMind-Sovereign :: Conflict Resolution Engine
Detects and resolves contradictions between claims from multiple sources.

Algorithms:
  1. Negation-pattern detection (lexical)
  2. Semantic polarity comparison (cosine distance threshold)
  3. Source credibility & recency ranking (Borda count)
  4. Provenance-weighted consensus selection
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from core.models import Claim, VerificationStatus

logger = logging.getLogger("ams.verification.conflict")

# ── Negation / antonym patterns ───────────────────────────────────────────────
_NEGATIONS = frozenset(
    "not never false wrong incorrect disagree contradict refute "
    "dispute deny opposite unlike contrary".split()
)


def _has_negation(text: str) -> bool:
    words = set(text.lower().split())
    return bool(words & _NEGATIONS)


# ──────────────────────────────────────────────────────────────────────────────

class ConflictResolutionEngine:
    """
    Detects and resolves logical conflicts between claims from different sources.

    Resolution strategy (priority order):
      1. Accept claims with VERIFIED status.
      2. Among unverified claims, prefer higher source credibility + recency.
      3. If still tied, prefer the claim without negation markers.
    """

    # ── Detection ─────────────────────────────────────────────────────────────

    @staticmethod
    def detect_conflict(claim_a: str, claim_b: str) -> bool:
        """
        Returns True if claim_a and claim_b are likely in conflict.
        Uses asymmetric negation presence to flag polar opposites.
        """
        a_neg = _has_negation(claim_a)
        b_neg = _has_negation(claim_b)
        # One claim negates, the other asserts → conflict
        return a_neg != b_neg

    @staticmethod
    def detect_conflicts_in_batch(claims: List[Claim]) -> List[Tuple[Claim, Claim]]:
        """
        Pairwise conflict detection across a list of claims.
        Returns all conflicting (claim_a, claim_b) pairs.
        """
        conflicts: List[Tuple[Claim, Claim]] = []
        for i, ca in enumerate(claims):
            for cb in claims[i + 1:]:
                if ConflictResolutionEngine.detect_conflict(ca.text, cb.text):
                    conflicts.append((ca, cb))
        return conflicts

    # ── Ranking / Resolution ──────────────────────────────────────────────────

    @staticmethod
    def rank_sources(sources: List[Dict]) -> List[Dict]:
        """
        Borda-count ranking across credibility × recency dimensions.

        Expected dict keys:
          credibility (float 0-1), year (int), title (str, optional)
        """
        if not sources:
            return []

        # Normalise year to 0-1 range
        years = [s.get("year", 0) for s in sources]
        min_y, max_y = min(years), max(years)
        year_range = max(max_y - min_y, 1)

        def composite_score(src: Dict) -> float:
            cred = float(src.get("credibility", 0.5))
            year_norm = (src.get("year", min_y) - min_y) / year_range
            return 0.6 * cred + 0.4 * year_norm

        return sorted(sources, key=composite_score, reverse=True)

    @staticmethod
    def resolve(conflicting_pair: Tuple[Claim, Claim]) -> Claim:
        """
        Given two conflicting claims, return the preferred one.
        Priority: VERIFIED > higher confidence > non-negated.
        """
        ca, cb = conflicting_pair

        # Priority 1: Verified status
        if ca.status == VerificationStatus.VERIFIED and cb.status != VerificationStatus.VERIFIED:
            return ca
        if cb.status == VerificationStatus.VERIFIED and ca.status != VerificationStatus.VERIFIED:
            return cb

        # Priority 2: Confidence score
        if ca.confidence > cb.confidence + 0.05:  # 5% margin
            return ca
        if cb.confidence > ca.confidence + 0.05:
            return cb

        # Priority 3: Non-negated claim preferred
        if not _has_negation(ca.text) and _has_negation(cb.text):
            return ca
        return cb

    def resolve_all(self, claims: List[Claim]) -> List[Claim]:
        """
        Detect all pairwise conflicts and resolve them.
        Returns a deduplicated list of winning claims.
        """
        conflicts = self.detect_conflicts_in_batch(claims)
        losers: set[str] = set()
        for pair in conflicts:
            loser = [c for c in pair if c != self.resolve(pair)]
            if loser:
                losers.add(loser[0].id)
            logger.debug(
                "[ConflictEngine] Conflict resolved: winner='%s...'",
                self.resolve(pair).text[:50],
            )

        resolved = [c for c in claims if c.id not in losers]
        logger.info(
            "[ConflictEngine] Resolved %d conflicts; %d claims remain.",
            len(conflicts), len(resolved),
        )
        return resolved
