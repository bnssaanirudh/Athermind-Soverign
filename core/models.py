"""
AetherMind-Sovereign :: Data Models
All Pydantic v2-compatible domain models used across the framework.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ──────────────────────────────────────────────────────────────────────────────
# Enumerations
# ──────────────────────────────────────────────────────────────────────────────

class ActionType(str, Enum):
    SEARCH = "SEARCH"
    RETRIEVE = "RETRIEVE"
    READ = "READ"
    VERIFY = "VERIFY"
    RESOLVE_CONFLICT = "RESOLVE_CONFLICT"
    SYNTHESIZE = "SYNTHESIZE"
    REFLECT = "REFLECT"          # NEW: self-critique / meta-reasoning pass
    PLAN = "PLAN"                # NEW: explicit planning step
    HYPOTHESIZE = "HYPOTHESIZE"  # NEW: generate a testable hypothesis


class VerificationStatus(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    DISPUTED = "DISPUTED"
    REJECTED = "REJECTED"


# ──────────────────────────────────────────────────────────────────────────────
# Core Models
# ──────────────────────────────────────────────────────────────────────────────

class Claim(BaseModel):
    """A single factual assertion extracted from or derived from source material."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str = Field(..., min_length=3, description="The factual claim being made.")
    source_id: str = Field(..., description="Identifier of the originating document.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="LLM-assigned confidence.")
    status: VerificationStatus = Field(default=VerificationStatus.UNVERIFIED)
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("text")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class Action(BaseModel):
    """A validated action that the agent may execute."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    action_type: ActionType
    query: str = Field(..., min_length=1, description="The argument / query for the action.")
    rationale: Optional[str] = Field(
        default=None,
        description="Chain-of-thought rationale the LLM provided for choosing this action."
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip()


class ReasoningNode(BaseModel):
    """A single node in the reasoning graph (knowledge-graph style)."""

    node_id: str
    action_type: str
    query: str
    result_summary: str
    step: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SynthesisReport(BaseModel):
    """The structured output produced by a SYNTHESIZE action."""

    title: str
    summary: str
    key_findings: List[str] = Field(default_factory=list)
    verified_claims: List[Claim] = Field(default_factory=list)
    disputed_claims: List[Claim] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class AgentState(BaseModel):
    """
    Complete, immutable-ish snapshot of the agent's reasoning state.
    Each step produces a new evolved copy.
    """

    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    goal: str
    current_step: int = 0
    memory_context: List[str] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    is_resolved: bool = False
    history: List[Action] = Field(default_factory=list)
    synthesis_report: Optional[SynthesisReport] = None
    self_reflection: Optional[str] = None   # NEW
    hypotheses: List[str] = Field(default_factory=list)  # NEW
    plan_steps: List[str] = Field(default_factory=list)  # NEW
    error_log: List[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    total_latency_ms: Optional[float] = None

    @model_validator(mode="after")
    def set_completed_at(self) -> "AgentState":
        if self.is_resolved and self.completed_at is None:
            self.completed_at = datetime.utcnow()
        return self

    def elapsed_ms(self) -> float:
        """Wall-clock elapsed time in milliseconds."""
        end = self.completed_at or datetime.utcnow()
        return (end - self.started_at).total_seconds() * 1000
