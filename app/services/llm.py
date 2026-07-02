from __future__ import annotations

import httpx

from app.core.config import settings
from app.models.schemas import CandidateProfile, JobDescription, MatchExplanation


class LLMExplanationService:
  """Optional LLM layer for human-readable match explanations."""

  def __init__(self) -> None:
    self.enabled = bool(settings.openai_api_key)

  async def enrich(self, candidate: CandidateProfile, job: JobDescription, scores: MatchExplanation) -> str:
    if not self.enabled:
      return self._template_summary(candidate, job, scores)

    prompt = (
      "You are a recruitment AI assistant. Write a concise 2-sentence explanation "
      "for why this candidate matches (or partially matches) the job.\n\n"
      f"Job: {job.title}\n"
      f"Required skills: {', '.join(job.required_skills) or 'not specified'}\n"
      f"Candidate: {candidate.name}\n"
      f"Candidate skills: {', '.join(candidate.skills) or 'not extracted'}\n"
      f"Semantic score: {scores.semantic_score}\n"
      f"Skill overlap: {scores.skill_overlap_score}\n"
      f"Experience score: {scores.experience_score}\n"
      f"Matched skills: {', '.join(scores.matched_skills) or 'none'}\n"
      f"Missing skills: {', '.join(scores.missing_skills) or 'none'}\n"
    )

    try:
      async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
          f"{settings.openai_base_url.rstrip('/')}/chat/completions",
          headers={"Authorization": f"Bearer {settings.openai_api_key}"},
          json={
            "model": settings.openai_model,
            "messages": [
              {"role": "system", "content": "Be concise and factual."},
              {"role": "user", "content": prompt},
            ],
            "max_tokens": 120,
            "temperature": 0.3,
          },
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
      return self._template_summary(candidate, job, scores)

  def _template_summary(self, candidate: CandidateProfile, job: JobDescription, scores: MatchExplanation) -> str:
    parts = [
      f"{candidate.name} scores {scores.overall_score:.0%} overall for {job.title}.",
    ]
    if scores.matched_skills:
      parts.append(f"Strong overlap on: {', '.join(scores.matched_skills[:5])}.")
    if scores.missing_skills:
      parts.append(f"Gaps include: {', '.join(scores.missing_skills[:5])}.")
    else:
      parts.append(scores.experience_fit)
    return " ".join(parts)
