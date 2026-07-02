# AI-Based Resume Matching System

**Portfolio project by Aavya Srivastava** — Postgraduate in Data Science

An AI-powered candidate–job matching engine that combines **sentence-transformer embeddings**, **FAISS vector search**, **ranking & classification modules**, and **FastAPI** REST APIs with explainable matching scores.

---

## Highlights

- **Semantic matching** — `all-MiniLM-L6-v2` embeddings for resume and job-description similarity
- **Vector search** — FAISS `IndexFlatIP` for fast top-k retrieval
- **Skill & experience extraction** — Regex-based classifier for skills, seniority, and years of experience
- **Hybrid ranking** — Weighted blend of semantic (50%), skill overlap (35%), and experience (15%) signals
- **Explainable scores** — Per-match breakdown of matched/missing skills and experience fit
- **Optional LLM explanations** — OpenAI-compatible API for natural-language summaries (falls back to templates without an API key)
- **Auto venv setup** — One-command environment creation and server launch

---

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
│  FastAPI    │────▶│  ResumeMatcher   │────▶│  FAISS Index│
│  REST API   │     │  (orchestrator)  │     │  (vectors)  │
└─────────────┘     └────────┬─────────┘     └─────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        Embeddings    Classifier       Ranker
     (sentence-T)   (skills/exp)   (hybrid score)
                             │
                             ▼
                      LLM Explanations
                    (optional, template fallback)
```

---

## Quick Start

### 1. Clone and run (auto-creates venv)

```bash
chmod +x run.sh scripts/setup_env.sh
./run.sh
```

On first run this will:
1. Create `.venv`
2. Install dependencies from `requirements.txt`
3. Copy `.env.example` → `.env`
4. Start the API at **http://localhost:8000**

Interactive docs: **http://localhost:8000/docs**

### Alternative: Makefile

```bash
make setup   # create venv + install deps
make run     # start server
make test    # run pytest
```

### Manual setup

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
uvicorn app.main:app --reload
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Service health and index stats |
| `GET` | `/api/v1/candidates` | List indexed candidates |
| `POST` | `/api/v1/candidates` | Index a new resume |
| `GET` | `/api/v1/jobs` | List job descriptions |
| `POST` | `/api/v1/jobs` | Add a job description |
| `POST` | `/api/v1/match` | Get top-ranked candidate matches |

### Example: Match candidates to a job

```bash
curl -X POST http://localhost:8000/api/v1/match \
  -H "Content-Type: application/json" \
  -d '{"job_id": "job-001", "top_k": 3}'
```

### Example: Ad-hoc match with free-text job description

```bash
curl -X POST http://localhost:8000/api/v1/match \
  -H "Content-Type: application/json" \
  -d '{
    "job_title": "Data Scientist",
    "job_description": "NLP and embedding-based search systems",
    "required_skills": ["python", "nlp", "embeddings"],
    "top_k": 5
  }'
```

### Example response

```json
[
  {
    "candidate_id": "cand-001",
    "candidate_name": "Aavya Srivastava",
    "job_id": "job-001",
    "job_title": "Data Scientist — NLP & Search",
    "rank": 1,
    "scores": {
      "semantic_score": 0.72,
      "skill_overlap_score": 0.75,
      "experience_score": 1.0,
      "overall_score": 0.7725,
      "matched_skills": ["machine learning", "nlp", "python", "sql"],
      "missing_skills": [],
      "experience_fit": "Strong experience fit for this role.",
      "summary": "Aavya Srivastava scores 77% overall..."
    }
  }
]
```

---

## Optional LLM Explanations

Set your API key in `.env`:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

Without a key, the system uses deterministic template-based explanations — fully functional for demos and portfolio use.

---

## Project Structure

```
├── app/
│   ├── api/routes.py          # FastAPI endpoints
│   ├── core/config.py         # Settings (pydantic-settings)
│   ├── models/schemas.py      # Request/response models
│   ├── services/
│   │   ├── embeddings.py      # Sentence-transformer encoding
│   │   ├── classifier.py      # FAISS index + skill extraction
│   │   ├── ranker.py          # Hybrid scoring & ranking
│   │   ├── llm.py             # Optional LLM explanations
│   │   └── matcher.py         # Pipeline orchestration
│   └── main.py                # FastAPI app entry point
├── scripts/setup_env.sh       # Venv + dependency installer
├── run.sh                     # Auto-venv launcher
├── tests/                     # Pytest suite
├── requirements.txt
└── Makefile
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI, Uvicorn |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector DB | FAISS (CPU) |
| LLM | OpenAI-compatible API (optional) |
| Config | pydantic-settings |
| Testing | pytest |

---

## Resume Bullet Mapping

> **AI-Based Resume Matching System** | LLMs, Embeddings, FAISS, FastAPI
>
> - Designed an AI-powered candidate-job matching engine using sentence-transformer embeddings, Large Language Models (LLMs), and FAISS vector search for semantic similarity.
> - Developed ranking and classification modules to extract candidate skills, experience levels, and compatibility scores from resumes and job descriptions.
> - Built REST APIs using FastAPI to retrieve top-ranked candidate matches with explainable matching scores for recruitment applications.

---

## License

MIT
