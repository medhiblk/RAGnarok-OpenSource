# TESLA RAGNAROK CORE – Financial RAG Engine

TESLA RAGNAROK CORE is an open financial-document RAG engine for experimentation, research, and portfolio demonstration.

This branch (`public-core`) is intentionally scoped to a clean core runtime:
- Single vector backend (`faiss`)
- Single LLM provider profile (`mistral`)
- Deterministic financial derivations and audit-aware query outputs
- Minimal API surface for query and ingestion

Enterprise extensions and advanced modules are maintained privately.

## Architecture (Public Core)

```text
PDF Documents
   |
   v
DocumentProcessor -> DataRefinery -> FAISS Vector Store
                                   |
                                   v
                           QueryEngine
                      (deterministic analytics
                       + financial audit checks)
                                   |
                                   v
                              FastAPI
                     /health /query /v1/documents
```

## Features

- Financial PDF ingestion pipeline (queue-based)
- Query orchestration with evidence retrieval
- Deterministic analytics and audit report sections in query output
- LRU cache for query-engine instances (`LLM_ENGINE_CACHE_MAX`)
- Backward-compatible request normalization (`provider/model` and legacy fields)
- Provider status endpoints for operational visibility

## API Endpoints

- `GET /health`
- `GET /ready`
- `GET /v1/config/status`
- `GET /v1/llm/options`
- `POST /query`
- `POST /v1/documents`
- `GET /v1/jobs/{job_id}`
- `GET /v1/documents/{document_id}`

## Quick Start (Local)

1. Create environment and install dependencies.
2. Copy `.env.example` to `.env`.
3. Set `MISTRAL_API_KEY`.
4. Start API.

```bash
cd /path/to/TESLA-RAGNAROK-CORE
cp .env.example .env
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Example Query Request

```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "content-type: application/json" \
  -d '{
    "session_id": "demo-session-1",
    "question": "What was Tesla revenue in 2023?",
    "provider": "mistral",
    "model": "mistral-small-latest"
  }'
```

## Example Query Response (trimmed)

```json
{
  "query": "What was Tesla revenue in 2023?",
  "response": "...",
  "intent": "financial_metric",
  "sources": ["Tesla_10-K_2023.pdf"],
  "metrics_data": {"revenue": {"2023": "..."}},
  "audit_report": {"summary": "..."},
  "llm_provider": "mistral",
  "llm_model": "mistral-small-latest"
}
```

## Minimal Ingestion Flow

```bash
curl -X POST "http://127.0.0.1:8000/v1/documents" \
  -F "file=@/absolute/path/to/your.pdf"
```

Then poll:

```bash
curl "http://127.0.0.1:8000/v1/jobs/<job_id>"
```

## Public Scope

This repository exposes a clean financial RAG core:
- Ingestion
- Retrieval
- Query orchestration
- Deterministic analytics
- Audit-aware responses

## Security Note

Do not commit secrets. Keep API keys in local environment variables only.
