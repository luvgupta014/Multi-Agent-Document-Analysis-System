# Multi-Agent Document Analysis System

A multi-agent RAG system built on FastAPI, ChromaDB, and a lightweight Model Context Protocol (MCP) message bus. A Manager Agent classifies incoming queries via structured JSON routing, dispatches work to Document, SQL, or Web Search specialists, checks retrieval relevance and prompt-injection guardrails, and streams grounded answers with source citations.

[![CI](https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Architecture

```mermaid
flowchart TB
    Client["User / Client"] --> UI["Streamlit UI - ui/app.py"]
    Client --> API["Manager REST API (:8002) - /query, /chat SSE, /upload"]
    UI --> API

    API --> SecurityGate["X-API-Key Auth & Per-IP Rate Limiter"]
    SecurityGate --> Manager["ManagerAgent - JSON Router & ConversationMemory"]

    Manager -->|"action: direct"| LLM["Swappable BaseLLM - Gemini, OpenAI, Ollama"]
    Manager -->|"document_retrieval / sql_query / web_search"| MCP["MCP Server (:8000) - Agent Registry & /send"]

    MCP --> DocSpec["Document Specialist (:8001) - HybridRetriever"]
    MCP --> SQLSpec["SQL Specialist (:8003) - Read-only SELECT SQLite"]
    MCP --> WebSpec["Web Search Specialist (:8004) - DuckDuckGo API"]

    DocSpec --> Chroma["ChromaDB (Cosine) + BM25 RRF + Cross-Encoder"]
    SQLSpec --> DB["SQLite - data/sample.db"]

    DocSpec -.->|"retrieved chunks"| Guard["Similarity Threshold (0.3) & Injection Filter"]
    Guard --> LLM
    Manager -.->|"optional spans"| Tracing["Langfuse Tracer"]
```

## Capabilities

- **Structured Multi-Agent Routing:** `ManagerAgent` emits JSON routing decisions across four paths: `document_retrieval`, `sql_query`, `web_search`, and `direct`, with rolling multi-turn `ConversationMemory`.
- **Hybrid Retrieval + Re-ranking:** Combines dense cosine vector search (`all-MiniLM-L6-v2` in ChromaDB) and `BM25Okapi` via Reciprocal Rank Fusion (`rrf_k: 60`), plus an optional `ms-marco-MiniLM-L-6-v2` cross-encoder re-ranker.
- **Swappable LLM Backends:** Unified `BaseLLM` interface with Google Gemini, OpenAI, and local Ollama implementations chosen in the settings, wrapped in `tenacity` retries.
- **Specialists over MCP:** Document retriever (`SpecialistAgent`), read-only `SELECT` SQLite runner (`SQLSpecialistAgent`), and DuckDuckGo search (`WebSearchSpecialistAgent`) register dynamically with the MCP server.
- **Multi-Format Ingestion:** Recursive and sentence-aware chunking for `.txt`, `.pdf` (`pypdf`), and `.docx` (`python-docx`) files, plus live indexing via `POST /upload`.
- **Streaming & UI:** `GET /chat` Server-Sent Events endpoint paired with a Streamlit chat frontend (`ui/app.py`) showing streaming tokens, expandable source citations, agent routing, and document upload.
- **Production Guardrails:** Minimum cosine similarity threshold (`Not found in documents` on low-relevance hits), regex-based prompt-injection filtering on retrieved chunks, optional `X-API-Key` auth, per-IP sliding-window rate limiting, and optional Langfuse tracing.

## Retrieval Evaluation

Measured on the 30 questions in [eval/golden_qa.yaml](eval/golden_qa.yaml), on a clean index built from the five files in `docs/sample_documents/`. Both setups use the same recursive chunking (500 characters):

| Metric | Dense only | Hybrid BM25 + dense (RRF) |
|---|---:|---:|
| Recall@1 | 0.367 | 0.367 |
| Recall@3 | 0.600 | 0.600 |
| Recall@5 | 0.767 | 0.733 |
| Recall@10 | 1.000 | 0.933 |
| MRR | 0.540 | 0.536 |

On this small set, hybrid search shows no measured benefit over dense search yet. The Recall@5 gap is a single question.

An earlier version of this table compared dense search on sentence-aware chunks with hybrid search on recursive chunks. Two settings changed at once, so it overstated the gain from hybrid search. Task 5 of the rebuild replaces this evaluation with labels that survive chunking changes, a temporary index and a CI quality gate, and the table will be re-measured then.

Run the offline evaluation harness:

```bash
uv run python eval/run_eval.py --no-ragas
```

It searches your local `chroma_db/` index, so any documents you have uploaded change its numbers. It also overwrites `eval/results.md`.

The retrieval settings (`top_k`, `similarity_threshold`, `hybrid`, `rerank`, `rrf_k`) and the chunking settings are described in [Configuration](#configuration).

## Quickstart

### 1. Install and Configure

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once, then:

```bash
git clone https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System
cd Multi-Agent-Document-Analysis-System

uv sync                  # creates .venv with Python 3.12 and the exact versions in uv.lock
cp .env.example .env     # works in PowerShell too
```

`uv sync` installs every dependency plus the dev tools (pytest, ruff, mypy, pre-commit). It takes PyTorch's CPU-only build on every platform. Prefix commands with `uv run` to use the environment without activating it.

Set `GEMINI_API_KEY` in `.env`, then check what the app will use with `uv run rag config show` (secrets are masked). See [Configuration](#configuration) for everything else.

### 2. Index Sample Documents

```bash
uv run python setup_knowledge_base.py
```

### 3. Start Services

Run in separate terminals:

```bash
# Terminal 1: MCP message router (:8000)
uv run python run_mcp_server.py

# Terminal 2: Document specialist (:8001)
uv run python run_specialist.py

# Optional additional specialists:
# uv run python run_sql_specialist.py   # SQL specialist (:8003)
# uv run python run_web_search.py       # Web search specialist (:8004)

# Terminal 3: Manager REST API (:8002) or interactive CLI
uv run rag serve api       # or: uv run python run_api.py (listens on all interfaces)
# uv run python run_manager.py

# Terminal 4 (optional): Streamlit chat UI (:8501)
uv run streamlit run ui/app.py
```

Or launch with Docker Compose:

```bash
docker compose up --build                 # message router, specialists and the index loader
docker compose --profile api up --build   # the same, plus the REST API on :8002
```

The image installs the exact versions from `uv.lock`. `.dockerignore` keeps `.env`, virtual environments, `chroma_db/` and logs out of the build, so your keys never end up inside an image. Compose passes `GEMINI_API_KEY` to the containers at run time instead. CI builds the image with a fake `.env` in place and fails if the file shows up inside.

### Example Requests

```bash
# Standard JSON query
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the churn model AUC-ROC?"}'

# SSE streaming chat
curl -N "http://localhost:8002/chat?q=How+does+the+ELT+pipeline+work"

# Upload a new document (.txt, .pdf, .docx)
curl -X POST http://localhost:8002/upload \
  -F "file=@data/rag_lewis_2020.pdf"
```

Include `-H "X-API-Key: <your-key>"` when `API_KEY` is set in `.env`.

## Configuration

All settings are typed and validated in [`rag_system/settings/`](rag_system/settings/), one module per section (`llm`, `retrieval`, `chunking`, `security`, `api`, `storage`, `observability` and more). Each value comes from the first of these sources that sets it:

1. an environment variable named `RAG__<SECTION>__<FIELD>`, for example `RAG__RETRIEVAL__TOP_K=8`
2. an older name that some fields still accept, such as `GEMINI_API_KEY`, `API_KEY`, `PORT` or `KB_CHUNK_SIZE`
3. the same names in `.env`
4. [`config.yaml`](config.yaml), which is empty in the repository; see the example inside it
5. the default in the section module

[`.env.example`](.env.example) lists every setting with its default. API keys are secrets: they are read only from the environment or `.env`, a secret in `config.yaml` is refused, and `rag config show` masks them. Invalid values, such as `RAG__RETRIEVAL__TOP_K=0` or a misspelled setting name, stop the app at startup with a message that names the setting. See [ADR 0003](docs/adr/0003-typed-settings-and-cli.md).

```bash
uv run rag config show                          # effective settings as YAML
RAG__RETRIEVAL__TOP_K=8 uv run rag config show  # PowerShell: $env:RAG__RETRIEVAL__TOP_K = "8"
```

### The `rag` command

| Command | What it does |
|---|---|
| `rag config show` | Print the effective settings, secrets masked |
| `rag serve api [--host] [--port]` | Run the REST API (default `127.0.0.1:8002`) |
| `rag serve mcp NAME [--transport stdio\|http]` | Run an MCP tool server from `rag_system/mcp_servers/` (Tasks 10 to 12 add them) |
| `rag eval`, `ingest`, `reindex`, `db`, `llm`, `chat`, `keys`, `admin` | Planned; each says which task builds it |

## API & MCP Reference

### Manager REST API (`:8002`)

| Endpoint | Method | Description |
|---|---|---|
| `/query` | `POST` | Synchronous question routing and answer synthesis |
| `/chat` | `GET` | Token-streamed answer via Server-Sent Events (`?q=...`) |
| `/upload` | `POST` | Multipart upload (`.txt`, `.pdf`, `.docx`) into ChromaDB |
| `/health` | `GET` | Service status and manager readiness |
| `/docs` | `GET` | OpenAPI / Swagger UI |

### MCP Server (`:8000`)

- `GET /mcp/v1/tools` — list registered specialist tools
- `POST /mcp/v1/tools/{tool_name}/invoke` — invoke a tool by name
- `POST /register`, `GET /agents`, `POST /send` — agent registration, discovery, and message dispatch

## Project Layout

```text
rag_system/
├── settings/               # Typed settings, one module per section (Task 3)
├── cli/                    # The `rag` command, one module per command group
├── tools/, mcp_servers/    # MCP tool logic and thin servers (Tasks 10-12)
├── agents/
│   ├── manager.py          # JSON routing, memory, guardrails, synthesis
│   ├── memory.py           # Rolling ConversationMemory window
│   ├── specialist.py       # Document retrieval specialist
│   ├── sql_specialist.py   # Read-only SQLite query specialist
│   └── web_search.py       # DuckDuckGo specialist with tenacity retries
├── api/
│   └── app.py              # FastAPI REST + SSE server, auth, rate limit, /upload
├── knowledge_base/
│   ├── base_store.py       # BaseVectorStore interface + ChromaVectorStore
│   ├── loader.py           # .txt, .pdf, .docx loading + recursive chunking
│   ├── retriever.py        # HybridRetriever (BM25 + Dense + RRF + CrossEncoder)
│   └── vector_store.py     # ChromaDB cosine wrapper
├── llm/
│   ├── base.py             # BaseLLM & LLMConfig abstractions
│   ├── factory.py          # Config-driven provider factory
│   ├── gemini.py           # Google Gemini backend
│   ├── ollama.py           # Local Ollama backend
│   └── openai_llm.py       # OpenAI-compatible backend
├── mcp_server/
│   ├── models.py           # Message, Tool, AgentRegistration schemas
│   ├── registry.py         # Agent registry
│   └── server.py           # MCP HTTP endpoints
└── utils/
    ├── logging_config.py   # Loguru rotation & JSON log option
    ├── metrics.py          # Query timing and success metrics
    ├── security.py         # Prompt-injection detection & chunk filtering
    └── tracing.py          # Optional Langfuse tracing with no-op fallback

ui/app.py                   # Streamlit chat interface
eval/                       # Golden QA dataset (30 Qs) & eval runner
data/                       # Public arXiv PDFs, text corpus, and SQLite demo DB
docs/                       # Sample knowledge-base files & deployment guide
tests/                      # Unit and integration tests
run_*.py                    # Entry points (MCP, specialists, API, CLI)
```

## Design Decisions

| Component | Choice | Rationale |
|---|---|---|
| Vector Store | ChromaDB behind `BaseVectorStore` | Local persistence with zero external infra; swappable via base class |
| Hybrid Search | BM25 + Cosine Dense + RRF (`k=60`) | Meant to catch exact terms (model names, metrics) that dense search can miss; on the current 30-question set it doesn't beat dense search (see [Retrieval Evaluation](#retrieval-evaluation)) |
| Chunking | Recursive (`500` chars, `50` overlap) | Preserves paragraph/sentence boundaries better than fixed slices |
| LLM Layer | `BaseLLM` + `tenacity` backoff | Provider-agnostic switching between Gemini, OpenAI, and Ollama; resilient to transient 429s |
| Agent Bus | HTTP/JSON MCP server | Keeps specialists decoupled and independently deployable |
| SQL Safety | Keyword blocklist + `SELECT` check | Enforced in Python (`_is_safe`) rather than trusting LLM prompt compliance |
| Guardrails | Score gate + regex injection filter | Rejects off-topic context (`< 0.3` similarity) and drops/redacts override payloads before synthesis |
| Observability | Optional Langfuse `Tracer` | Instruments route/retrieve/synthesize spans when keys are set; degrades to no-op locally |

## Deployment

> [!WARNING]
> [render.yaml](render.yaml) is the legacy four-service Blueprint. It exposes the internal message bus and the specialist's `/ingest` endpoint without authentication, and its builds now fail because `requirements.txt` was removed. Don't deploy it, and suspend any services it created. Task 25 of the rebuild replaces it.

[docs/deployment.md](docs/deployment.md) describes the legacy Render setup and a single Docker web service.

## Testing & CI

```bash
uv run ruff check .            # lint
uv run ruff format --check .   # formatting
uv run mypy                    # type check
uv run pytest --cov            # tests; fails below the coverage floor in pyproject.toml
```

Install the git hooks once with `uv run pre-commit install`. Before each commit they run ruff, ruff-format and [gitleaks](https://github.com/gitleaks/gitleaks), which blocks commits that contain API keys or other secrets. The first run takes a few minutes while pre-commit sets up the hooks.

[CI](.github/workflows/ci.yml) runs on every push and pull request to `master`:

| Job | What it checks |
|---|---|
| `lint` | `ruff check` and `ruff format --check` |
| `typecheck` | `mypy`: lenient for the existing code, strict for new packages |
| `test` | `pytest` with coverage; fails below 82% |
| `docker` | builds the image with a fake `.env` in place, then fails if `.env`, a virtual environment, `chroma_db/`, logs or `.git` made it into the image |

Each job installs the exact versions from `uv.lock` with `uv sync --locked`, which also fails if `uv.lock` is out of date with `pyproject.toml`.
