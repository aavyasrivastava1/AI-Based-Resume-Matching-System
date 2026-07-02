from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from sentence_transformers import SentenceTransformer

from app.core.config import settings


class EmbeddingService:
  """Generates dense vector representations using sentence-transformers."""

  def __init__(self, model_name: Optional[str] = None) -> None:
    self.model_name = model_name or settings.embedding_model
    self._model: Optional[SentenceTransformer] = None

  @property
  def model(self) -> SentenceTransformer:
    if self._model is None:
      self._model = SentenceTransformer(self.model_name)
    return self._model

  def encode(self, texts: list[str]) -> list[list[float]]:
    vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()

  def encode_one(self, text: str) -> list[float]:
    return self.encode([text])[0]

  @property
  def dimension(self) -> int:
    return self.model.get_sentence_embedding_dimension()


@lru_cache
def get_embedding_service() -> EmbeddingService:
  return EmbeddingService()
