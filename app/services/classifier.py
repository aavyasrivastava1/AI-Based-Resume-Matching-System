from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from app.core.config import settings
from app.models.schemas import CandidateProfile, ExperienceLevel
from app.services.embeddings import EmbeddingService, get_embedding_service

SKILL_PATTERNS = {
  "python": r"\bpython\b",
  "sql": r"\bsql\b",
  "machine learning": r"\bmachine learning\b|\bml\b",
  "deep learning": r"\bdeep learning\b",
  "nlp": r"\bnlp\b|natural language processing",
  "data science": r"\bdata scien",
  "statistics": r"\bstatistic",
  "pandas": r"\bpandas\b",
  "numpy": r"\bnumpy\b",
  "scikit-learn": r"\bscikit-?learn\b|\bsklearn\b",
  "tensorflow": r"\btensorflow\b",
  "pytorch": r"\bpytorch\b",
  "fastapi": r"\bfastapi\b",
  "docker": r"\bdocker\b",
  "kubernetes": r"\bkubernetes\b|\bk8s\b",
  "aws": r"\baws\b|amazon web services",
  "azure": r"\bazure\b",
  "gcp": r"\bgcp\b|google cloud",
  "spark": r"\bspark\b|pyspark",
  "tableau": r"\btableau\b",
  "power bi": r"\bpower bi\b",
  "r": r"\br programming\b|\br language\b|\br studio\b",
  "java": r"\bjava\b",
  "javascript": r"\bjavascript\b|\bjs\b",
  "react": r"\breact\b",
  "git": r"\bgit\b",
  "llm": r"\bllm\b|large language model",
  "embeddings": r"\bembedding",
  "faiss": r"\bfaiss\b",
  "etl": r"\betl\b",
  "a/b testing": r"\ba/?b test",
}

EXPERIENCE_KEYWORDS = {
  ExperienceLevel.ENTRY: [r"\bintern\b", r"\bentry[\s-]?level\b", r"\bjunior\b", r"\bgraduate\b"],
  ExperienceLevel.MID: [r"\bmid[\s-]?level\b", r"\bassociate\b", r"\b2[\s-]?4 years\b"],
  ExperienceLevel.SENIOR: [r"\bsenior\b", r"\b5\+?\s*years\b", r"\b6[\s-]?10 years\b"],
  ExperienceLevel.LEAD: [r"\blead\b", r"\bprincipal\b", r"\bstaff\b", r"\bmanager\b", r"\b10\+?\s*years\b"],
}


class ResumeClassifier:
  """Extracts skills, experience level, and years of experience from resume text."""

  def extract_skills(self, text: str) -> list[str]:
    lowered = text.lower()
    found = []
    for skill, pattern in SKILL_PATTERNS.items():
      if re.search(pattern, lowered):
        found.append(skill)
    return sorted(found)

  def extract_experience_level(self, text: str) -> ExperienceLevel:
    lowered = text.lower()
    for level in (ExperienceLevel.LEAD, ExperienceLevel.SENIOR, ExperienceLevel.MID, ExperienceLevel.ENTRY):
      for pattern in EXPERIENCE_KEYWORDS[level]:
        if re.search(pattern, lowered):
          return level
    return ExperienceLevel.MID

  def extract_years_experience(self, text: str) -> float:
    patterns = [
      r"(\d+(?:\.\d+)?)\+?\s*years?\s+(?:of\s+)?experience",
      r"experience[:\s]+(\d+(?:\.\d+)?)\+?\s*years?",
    ]
    for pattern in patterns:
      match = re.search(pattern, text.lower())
      if match:
        return float(match.group(1))
    return 0.0

  def profile_from_text(self, candidate_id: str, name: str, resume_text: str) -> CandidateProfile:
    return CandidateProfile(
      id=candidate_id,
      name=name,
      resume_text=resume_text,
      skills=self.extract_skills(resume_text),
      experience_level=self.extract_experience_level(resume_text),
      years_experience=self.extract_years_experience(resume_text),
    )


class VectorStore:
  """FAISS-backed vector index for semantic resume search."""

  def __init__(self, embedding_service: Optional[EmbeddingService] = None) -> None:
    self.embedding_service = embedding_service or get_embedding_service()
    self.index: Optional[faiss.IndexFlatIP] = None
    self.candidates: list[CandidateProfile] = []
    self._index_path = Path(settings.index_dir)

  def _ensure_index(self, dimension: int) -> None:
    if self.index is None:
      self.index = faiss.IndexFlatIP(dimension)

  def add_candidate(self, profile: CandidateProfile) -> None:
    vector = np.array([self.embedding_service.encode_one(profile.resume_text)], dtype=np.float32)
    self._ensure_index(vector.shape[1])
    assert self.index is not None
    self.candidates.append(profile)
    self.index.add(vector)

  def search(self, query_text: str, top_k: int = 5) -> list[tuple[CandidateProfile, float]]:
    if not self.candidates or self.index is None:
      return []

    query = np.array([self.embedding_service.encode_one(query_text)], dtype=np.float32)
    k = min(top_k, len(self.candidates))
    scores, indices = self.index.search(query, k)

    results: list[tuple[CandidateProfile, float]] = []
    for idx, score in zip(indices[0], scores[0]):
      if idx < 0:
        continue
      results.append((self.candidates[idx], float(score)))
    return results

  def save(self) -> None:
    self._index_path.mkdir(parents=True, exist_ok=True)
    if self.index is not None:
      faiss.write_index(self.index, str(self._index_path / "resumes.index"))
    with (self._index_path / "candidates.json").open("w", encoding="utf-8") as f:
      json.dump([c.model_dump() for c in self.candidates], f, indent=2)

  def load(self) -> bool:
    index_file = self._index_path / "resumes.index"
    candidates_file = self._index_path / "candidates.json"
    if not index_file.exists() or not candidates_file.exists():
      return False

    self.index = faiss.read_index(str(index_file))
    with candidates_file.open(encoding="utf-8") as f:
      raw = json.load(f)
    self.candidates = [CandidateProfile.model_validate(item) for item in raw]
    return True

  @property
  def size(self) -> int:
    return len(self.candidates)
