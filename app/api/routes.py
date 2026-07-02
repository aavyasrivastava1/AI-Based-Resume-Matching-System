from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.models.schemas import (
  HealthResponse,
  IndexCandidateRequest,
  JobDescription,
  MatchRequest,
  MatchResult,
)
from app.services.llm import LLMExplanationService
from app.services.matcher import get_matcher

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
  matcher = get_matcher()
  return HealthResponse(
    status="ok",
    embedding_model=settings.embedding_model,
    indexed_candidates=matcher.candidate_count,
    llm_explanations_enabled=LLMExplanationService().enabled,
  )


@router.get("/candidates")
async def list_candidates():
  matcher = get_matcher()
  return [c.model_dump() for c in matcher.list_candidates()]


@router.post("/candidates")
async def index_candidate(payload: IndexCandidateRequest):
  matcher = get_matcher()
  profile = matcher.index_candidate(payload.id, payload.name, payload.resume_text)
  return profile.model_dump()


@router.get("/jobs")
async def list_jobs():
  matcher = get_matcher()
  return [j.model_dump() for j in matcher.list_jobs()]


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
  matcher = get_matcher()
  job = matcher.get_job(job_id)
  if not job:
    raise HTTPException(status_code=404, detail="Job not found")
  return job.model_dump()


@router.post("/jobs", response_model=JobDescription)
async def create_job(job: JobDescription):
  matcher = get_matcher()
  return matcher.add_job(job)


@router.post("/match", response_model=list[MatchResult])
async def match_candidates(payload: MatchRequest):
  matcher = get_matcher()

  if payload.job_id:
    job = matcher.get_job(payload.job_id)
    if not job:
      raise HTTPException(status_code=404, detail="Job not found")
  elif payload.job_description:
    job = JobDescription(
      id="adhoc",
      title=payload.job_title,
      description=payload.job_description,
      required_skills=payload.required_skills,
    )
  else:
    raise HTTPException(status_code=400, detail="Provide job_id or job_description")

  return await matcher.match(job, top_k=payload.top_k)
