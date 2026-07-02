from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ExperienceLevel(str, Enum):
    ENTRY = "entry"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"


class CandidateProfile(BaseModel):
    id: str
    name: str
    resume_text: str
    skills: list[str] = Field(default_factory=list)
    experience_level: ExperienceLevel = ExperienceLevel.MID
    years_experience: float = 0.0


class JobDescription(BaseModel):
    id: str
    title: str
    description: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience_years: float = 0.0
    experience_level: ExperienceLevel = ExperienceLevel.MID


class MatchExplanation(BaseModel):
    semantic_score: float = Field(ge=0, le=1, description="Cosine similarity from embeddings")
    skill_overlap_score: float = Field(ge=0, le=1)
    experience_score: float = Field(ge=0, le=1)
    overall_score: float = Field(ge=0, le=1)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    experience_fit: str = ""
    summary: str = ""


class MatchResult(BaseModel):
    candidate_id: str
    candidate_name: str
    job_id: str
    job_title: str
    rank: int
    scores: MatchExplanation


class MatchRequest(BaseModel):
    job_id: Optional[str] = None
    job_description: Optional[str] = None
    job_title: str = "Untitled Role"
    required_skills: list[str] = Field(default_factory=list)
    top_k: Optional[int] = None


class IndexCandidateRequest(BaseModel):
    id: str
    name: str
    resume_text: str


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    indexed_candidates: int
    llm_explanations_enabled: bool
