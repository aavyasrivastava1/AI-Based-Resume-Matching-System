from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.services.matcher import get_matcher


@asynccontextmanager
async def lifespan(_: FastAPI):
  get_matcher().bootstrap()
  yield


app = FastAPI(
  title=settings.app_name,
  description=(
    "AI-powered candidate-job matching using sentence-transformer embeddings, "
    "FAISS vector search, and optional LLM explanations."
  ),
  version="1.0.0",
  lifespan=lifespan,
)

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1", tags=["matching"])


@app.get("/")
async def root():
  return {
    "project": settings.app_name,
    "docs": "/docs",
    "health": "/api/v1/health",
    "author": "Aavya Srivastava — Postgraduate in Data Science",
  }
