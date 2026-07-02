from __future__ import annotations

from app.models.schemas import CandidateProfile, ExperienceLevel, JobDescription, MatchExplanation


LEVEL_ORDER = {
  ExperienceLevel.ENTRY: 0,
  ExperienceLevel.MID: 1,
  ExperienceLevel.SENIOR: 2,
  ExperienceLevel.LEAD: 3,
}


class MatchRanker:
  """Combines semantic, skill-overlap, and experience signals into ranked matches."""

  def skill_overlap(self, candidate_skills: list[str], required: list[str], preferred: list[str]) -> tuple[float, list[str], list[str]]:
    candidate_set = {s.lower() for s in candidate_skills}
    required_set = {s.lower() for s in required}
    preferred_set = {s.lower() for s in preferred}
    all_required = required_set or preferred_set

    if not all_required:
      return 1.0, list(candidate_set), []

    matched = sorted(candidate_set & all_required)
    missing = sorted(all_required - candidate_set)
    overlap = len(matched) / len(all_required)
    return overlap, matched, missing

  def experience_score(self, candidate: CandidateProfile, job: JobDescription) -> tuple[float, str]:
    years_ok = candidate.years_experience >= job.min_experience_years
    level_gap = LEVEL_ORDER[candidate.experience_level] - LEVEL_ORDER[job.experience_level]

    if years_ok and level_gap >= 0:
      score = 1.0
      fit = "Strong experience fit for this role."
    elif years_ok or level_gap == -1:
      score = 0.75
      fit = "Reasonable experience fit with minor gaps."
    elif level_gap == -2:
      score = 0.5
      fit = "Candidate is earlier in career than the role expects."
    else:
      score = 0.25
      fit = "Significant experience gap for this role."

    if candidate.years_experience and job.min_experience_years:
      fit += f" Candidate: {candidate.years_experience:g} yrs | Required: {job.min_experience_years:g}+ yrs."

    return score, fit

  def build_explanation(
    self,
    candidate: CandidateProfile,
    job: JobDescription,
    semantic_score: float,
  ) -> MatchExplanation:
    skill_score, matched, missing = self.skill_overlap(
      candidate.skills,
      job.required_skills,
      job.preferred_skills,
    )
    exp_score, exp_fit = self.experience_score(candidate, job)

    overall = 0.5 * semantic_score + 0.35 * skill_score + 0.15 * exp_score

    return MatchExplanation(
      semantic_score=round(semantic_score, 4),
      skill_overlap_score=round(skill_score, 4),
      experience_score=round(exp_score, 4),
      overall_score=round(overall, 4),
      matched_skills=matched,
      missing_skills=missing,
      experience_fit=exp_fit,
    )

  def rank(
    self,
    candidates_with_scores: list[tuple[CandidateProfile, float]],
    job: JobDescription,
  ) -> list[tuple[CandidateProfile, MatchExplanation]]:
    ranked: list[tuple[CandidateProfile, MatchExplanation]] = []
    for candidate, semantic_score in candidates_with_scores:
      explanation = self.build_explanation(candidate, job, semantic_score)
      ranked.append((candidate, explanation))

    ranked.sort(key=lambda item: item[1].overall_score, reverse=True)
    return ranked
