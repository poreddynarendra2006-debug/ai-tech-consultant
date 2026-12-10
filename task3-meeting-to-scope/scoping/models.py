"""Structured outputs passed between agents. Each agent's output is validated against one of these schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Requirement(BaseModel):
    id: str = Field(description="REQ-001 style id. For a follow-up meeting, reuse the baseline id of the same requirement; "
                                "use NEW-1, NEW-2 for requirements not in the baseline")
    title: str
    description: str
    priority: Literal["must", "should", "could"]
    status: Literal["confirmed", "unclear", "disputed"]
    origin: Literal["explicit", "inferred"] = Field(description="explicit = the client asked for it; inferred = our deduction")
    source_lines: list[int] = Field(description="Transcript line numbers that support this requirement")
    quote: str = Field(description="Short exact quote from the transcript")


class Extraction(BaseModel):
    requirements: list[Requirement]
    decisions: list[str]
    constraints: list[str] = Field(description="Budget, deadline, technical or business constraints, with their values")
    open_questions: list[str]
    client_commitments: list[str] = Field(description="Things the client promised to provide or do")


class MergedRequirements(Extraction):
    removed_ids: list[str] = Field(default_factory=list,
                                   description="Baseline requirement ids the client explicitly dropped in this meeting")
    deadline: str = Field(description="Agreed deadline as stated, or 'not agreed'")
    budget: str = Field(description="Budget as stated, or 'not discussed'")


class Feasibility(BaseModel):
    requirement_id: str
    verdict: Literal["existing_configuration", "existing_with_limitation", "custom_development", "needs_clarification"]
    explanation: str
    kb_sources: list[str] = Field(default_factory=list)


class FeasibilityVerdict(BaseModel):
    verdict: Literal["existing_configuration", "existing_with_limitation", "custom_development", "needs_clarification"]
    explanation: str = Field(description="One or two sentences, citing what the help center says")


class Deliverable(BaseModel):
    id: str = Field(description="D-1, D-2, ...")
    title: str
    requirement_ids: list[str]
    description: str
    acceptance_criteria: list[str] = Field(description="Testable statements the client can verify")


class Scope(BaseModel):
    objective: str
    current_problem: str
    deliverables: list[Deliverable]
    exclusions: list[str]
    assumptions: list[str]
    dependencies: list[str]
    client_responsibilities: list[str]
    open_questions: list[str]
    risks: list[str]


class EstimateTask(BaseModel):
    deliverable_id: str
    name: str
    hours_low: float
    hours_likely: float
    hours_high: float
    reasoning: str


class Estimate(BaseModel):
    tasks: list[EstimateTask]
    confidence: Literal["low", "medium", "high"]
    assumptions: list[str]


class ProposalDoc(BaseModel):
    markdown: str = Field(description="Client-ready proposal in Markdown")
