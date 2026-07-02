import pytest

from app.models.schemas import CandidateProfile, ExperienceLevel, JobDescription
from app.services.classifier import ResumeClassifier
from app.services.ranker import MatchRanker


@pytest.fixture
def classifier() -> ResumeClassifier:
  return ResumeClassifier()


@pytest.fixture
def ranker() -> MatchRanker:
  return MatchRanker()


def test_extract_skills(classifier: ResumeClassifier):
  text = "Experienced in Python, SQL, machine learning, FastAPI, and FAISS vector search."
  skills = classifier.extract_skills(text)
  assert "python" in skills
  assert "sql" in skills
  assert "machine learning" in skills
  assert "fastapi" in skills
  assert "faiss" in skills


def test_extract_experience_level(classifier: ResumeClassifier):
  senior_text = "Senior Data Scientist with 7 years of experience."
  entry_text = "Recent graduate seeking an entry-level data analyst role."
  assert classifier.extract_experience_level(senior_text) == ExperienceLevel.SENIOR
  assert classifier.extract_experience_level(entry_text) == ExperienceLevel.ENTRY


def test_skill_overlap(ranker: MatchRanker):
  score, matched, missing = ranker.skill_overlap(
    ["python", "sql", "faiss"],
    ["python", "nlp", "sql"],
    [],
  )
  assert score == pytest.approx(2 / 3)
  assert "python" in matched
  assert "sql" in matched
  assert "nlp" in missing


def test_overall_ranking(ranker: MatchRanker):
  job = JobDescription(
    id="job-1",
    title="ML Engineer",
    description="Build embedding search systems",
    required_skills=["python", "embeddings", "faiss"],
    min_experience_years=2,
    experience_level=ExperienceLevel.MID,
  )
  strong = CandidateProfile(
    id="1",
    name="Strong",
    resume_text="",
    skills=["python", "embeddings", "faiss", "fastapi"],
    experience_level=ExperienceLevel.MID,
    years_experience=3,
  )
  weak = CandidateProfile(
    id="2",
    name="Weak",
    resume_text="",
    skills=["tableau"],
    experience_level=ExperienceLevel.ENTRY,
    years_experience=0,
  )

  ranked = ranker.rank([(weak, 0.4), (strong, 0.85)], job)
  assert ranked[0][0].name == "Strong"
  assert ranked[0][1].overall_score > ranked[1][1].overall_score
