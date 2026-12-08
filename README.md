# AI Document Summarization & Q&A Microservice

A production-oriented FastAPI microservice for document summarization, context-grounded question answering, asynchronous batch processing, and automated AI quality evaluation.

> Built as an open-source reference implementation showcasing backend REST API design, LLM integration patterns, evaluation harnesses, and containerized/CI workflows.

## Architecture

```text
Client / Frontend
   │
   ▼
FastAPI (main.py) ──► Request Timing Middleware (X-Process-Time-Ms)
   │
   ▼
API Router (api/routes.py)
   ├── POST /api/v1/summarize        ──► Pydantic Validation ──► LLMService
   ├── POST /api/v1/ask              ──► Pydantic Validation ──► LLMService
   ├── POST /api/v1/jobs/summarize   ──► BackgroundTasks     ──► JobStore
   ├── GET  /api/v1/jobs/{job_id}    ──► Poll Async Job Results
   └── GET  /api/v1/health           ──► Service & Active Mode Check
```

### Dual Execution Modes (`services/llm_service.py`)
1. **OpenAI-Compatible Mode (`openai`)**: Activated automatically when `OPENAI_API_KEY` is provided. Uses `AsyncOpenAI` (supporting `OPENAI_MODEL` and custom `OPENAI_BASE_URL` for OpenAI, Groq, OpenRouter, or Ollama).
2. **Deterministic Local NLP Mode (`local`)**: Activated automatically when no API key is configured. Uses normalized term-frequency extractive summarization and unigram/bigram lexical grounding with calibrated confidence scores and unanswerable-question detection.

## Project Structure

```text
.
├── api/
│   └── routes.py           # Versioned FastAPI routes (/api/v1)
├── eval/
│   ├── dataset.json        # Benchmark dataset for summarization & Q&A
│   └── evaluate.py         # Automated evaluation runner & threshold checks
├── models/
│   └── schemas.py          # Pydantic v2 request/response models & constraints
├── services/
│   ├── job_store.py        # Async in-memory batch job manager
│   └── llm_service.py      # OpenAI + deterministic local NLP service
├── tests/
│   ├── test_api.py         # FastAPI TestClient integration tests
│   └── test_llm_service.py # Unit tests for local & mocked OpenAI paths
├── .github/workflows/ci.yml
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── main.py
├── requirements.txt
└── requirements-dev.txt
```

## Quick Start

### 1. Local Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn main:app --reload
```
Interactive API docs are available at `http://localhost:8000/docs`.

### 2. Docker Compose
```bash
docker compose up --build
```

## Example API Calls

**Health check**
```bash
curl http://localhost:8000/api/v1/health
```

**Summarize text**
```bash
curl -X POST http://localhost:8000/api/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "FastAPI is a modern Python web framework built on standard type hints. It validates requests using Pydantic and natively supports async endpoints for LLM workloads.",
    "max_length": 140,
    "max_sentences": 2
  }'
```

**Ask a context-grounded question**
```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "context": "Uvicorn serves the FastAPI application on port 8000 inside a Python 3.11 slim container.",
    "question": "Which port does Uvicorn serve the application on?"
  }'
```

**Submit an async batch summarization job**
```bash
curl -X POST http://localhost:8000/api/v1/jobs/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {"id": "doc-1", "text": "FastAPI validates incoming JSON payloads automatically with Pydantic."},
      {"id": "doc-2", "text": "GitHub Actions runs pytest and the evaluation suite on every push."}
    ],
    "max_length": 120,
    "max_sentences": 1
  }'
```

## Running Tests & AI Evaluation

```bash
pytest -v tests/
python eval/evaluate.py
```

Latest local benchmark (`LLM_MODE=local`):
- **Summarization Keyword Recall:** `0.833`
- **Summarization ROUGE-1 F1:** `0.769`
- **Average Compression Ratio:** `0.618`
- **Q&A Grounding & Refusal Accuracy:** `1.000` (4/4)
