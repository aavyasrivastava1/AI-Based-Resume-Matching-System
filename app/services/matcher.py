from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.models.schemas import (
  CandidateProfile,
  ExperienceLevel,
  JobDescription,
  MatchExplanation,
  MatchResult,
)
from app.services.classifier import ResumeClassifier, VectorStore
from app.services.llm import LLMExplanationService
from app.services.ranker import MatchRanker


class ResumeMatcher:
  """End-to-end candidate-job matching pipeline."""

  def __init__(self) -> None:
    self.classifier = ResumeClassifier()
    self.vector_store = VectorStore()
    self.ranker = MatchRanker()
    self.llm = LLMExplanationService()
    self.jobs: dict[str, JobDescription] = {}
    self._loaded = False

  def bootstrap(self) -> None:
    if self._loaded:
      return

    if self.vector_store.load():
      self._loaded = True
      self._load_jobs()
      return

    self._seed_sample_data()
    self.vector_store.save()
    self._save_jobs()
    self._loaded = True

  def _data_dir(self) -> Path:
    return Path(settings.data_dir)

  def _load_jobs(self) -> None:
    jobs_file = self._data_dir() / "jobs.json"
    if not jobs_file.exists():
      return
    with jobs_file.open(encoding="utf-8") as f:
      raw = json.load(f)
    self.jobs = {item["id"]: JobDescription.model_validate(item) for item in raw}

  def _save_jobs(self) -> None:
    jobs_file = self._data_dir() / "jobs.json"
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    with jobs_file.open("w", encoding="utf-8") as f:
      json.dump([job.model_dump() for job in self.jobs.values()], f, indent=2)

  def _seed_sample_data(self) -> None:
    sample_resumes = [
      (
        "cand-001",
        "Aavya Srivastava",
        """
        Postgraduate in Data Science with expertise in machine learning, NLP, and statistical modeling.
        Built an AI-powered resume matching engine using sentence-transformer embeddings, LLMs, and FAISS.
        Skills: Python, SQL, scikit-learn, PyTorch, FastAPI, Docker, AWS.
        3 years of experience in data science and ML engineering roles.
        """,
      ),
      (
        "cand-002",
        "Rohan Mehta",
        """
        Senior Data Scientist with 7 years of experience leading ML projects in fintech.
        Deep learning, NLP, A/B testing, Spark, and cloud deployments on GCP.
        Proficient in Python, TensorFlow, and production ML pipelines.
        """,
      ),
      (
        "cand-003",
        "Priya Nair",
        """
        Entry-level data analyst with internship experience in SQL, Tableau, and Power BI.
        Graduate in Statistics. Familiar with Python and pandas for reporting workflows.
        """,
      ),
      (
        "cand-004",
        "James Chen",
        """
        ML Engineer with 5 years building recommendation systems and search ranking models.
        Expert in embeddings, FAISS, LLMs, FastAPI microservices, Kubernetes, and AWS.
        Strong background in NLP and information retrieval.
        """,
      ),
    ]

    for candidate_id, name, text in sample_resumes:
      profile = self.classifier.profile_from_text(candidate_id, name, text)
      self.vector_store.add_candidate(profile)

    self.jobs = {
      "job-001": JobDescription(
        id="job-001",
        title="Data Scientist — NLP & Search",
        description=(
          "Build semantic search and ranking systems for recruitment using embeddings and vector databases. "
          "Collaborate with product teams to deliver explainable matching scores via REST APIs."
        ),
        required_skills=["python", "machine learning", "nlp", "sql"],
        preferred_skills=["embeddings", "faiss", "fastapi", "llm"],
        min_experience_years=2.0,
        experience_level=ExperienceLevel.MID,
      ),
      "job-002": JobDescription(
        id="job-002",
        title="Senior ML Engineer",
        description="Lead end-to-end ML platform development including model serving, monitoring, and MLOps.",
        required_skills=["python", "deep learning", "docker", "kubernetes"],
        preferred_skills=["pytorch", "aws", "spark"],
        min_experience_years=5.0,
        experience_level=ExperienceLevel.SENIOR,
      ),
      "job-003": JobDescription(
        id="job-003",
        title="Junior Data Analyst",
        description="Support business reporting, dashboards, and ad-hoc SQL analysis for stakeholders.",
        required_skills=["sql", "tableau", "python"],
        preferred_skills=["power bi", "pandas"],
        min_experience_years=0.0,
        experience_level=ExperienceLevel.ENTRY,
      ),
    }

  def index_candidate(self, candidate_id: str, name: str, resume_text: str) -> CandidateProfile:
    profile = self.classifier.profile_from_text(candidate_id, name, resume_text)
    self.vector_store.add_candidate(profile)
    self.vector_store.save()
    return profile

  def list_candidates(self) -> list[CandidateProfile]:
    return list(self.vector_store.candidates)

  def list_jobs(self) -> list[JobDescription]:
    return list(self.jobs.values())

  def get_job(self, job_id: str) -> Optional[JobDescription]:
    return self.jobs.get(job_id)

  def add_job(self, job: JobDescription) -> JobDescription:
    self.jobs[job.id] = job
    self._save_jobs()
    return job

  async def match(
    self,
    job: JobDescription,
    top_k: Optional[int] = None,
  ) -> list[MatchResult]:
    k = top_k or settings.top_k
    query_text = f"{job.title}\n{job.description}\nSkills: {', '.join(job.required_skills + job.preferred_skills)}"
    semantic_hits = self.vector_store.search(query_text, top_k=max(k, len(self.vector_store.candidates)))
    ranked = self.ranker.rank(semantic_hits, job)

    results: list[MatchResult] = []
    for rank, (candidate, scores) in enumerate(ranked[:k], start=1):
      summary = await self.llm.enrich(candidate, job, scores)
      explanation = scores.model_copy(update={"summary": summary})
      results.append(
        MatchResult(
          candidate_id=candidate.id,
          candidate_name=candidate.name,
          job_id=job.id,
          job_title=job.title,
          rank=rank,
          scores=explanation,
        )
      )
    return results

  @property
  def candidate_count(self) -> int:
    return self.vector_store.size


_matcher: Optional[ResumeMatcher] = None


def get_matcher() -> ResumeMatcher:
  global _matcher
  if _matcher is None:
    _matcher = ResumeMatcher()
    _matcher.bootstrap()
  return _matcher
