# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Versioned API under `/v1` (`/v1/query`, `/v1/chat`, `/v1/upload`, `/v1/health`), built by `rag_system.api.v1.app.create_app(settings)`. See [ADR 0004](docs/adr/0004-versioned-api-contract.md).
- Per-session conversation memory: `session_id` on `/v1/query` (body) and `/v1/chat` (query parameter, `X-Session-ID` response header); the server creates one when it's missing. At most `api.max_sessions` (500) conversations, forgotten after `api.session_idle_minutes` (30).
- One JSON error shape, `{"error": {"code", "message", "request_id"}}`, for every API error including 404, 413, 422 and 500.
- `X-Request-ID` on every API response and in every log line.
- Upload validation (`rag_system/api/v1/uploads.py`): 10 MiB limit (`api.max_upload_mb`), extension allowlist, file-signature checks, DOCX unpacked-size check, safe filenames.
- Request body limits (1 MiB; uploads 10 MiB plus framing) and a 4,000-character question limit (`api.max_question_chars`).
- Settings `api.cors_origins`, `api.rate_limit_max_clients`, `api.max_question_chars`, `api.max_upload_mb`, `api.max_sessions`, `api.session_idle_minutes`.
- `rag eval retrieval`: Recall@1/3/5/10, MRR, nDCG@10, p50/p95 search time and the top-score spread for answerable versus unanswerable questions, on a temporary index of `eval/corpus.yaml`. Each run is saved to `eval/results/<timestamp>_<commit>/` as JSON and Markdown, with the git commit and a config hash.
- `rag eval retrieval --matrix eval/matrix.yaml` compares dense, hybrid and hybrid + reranker on one index.
- Retrieval quality gate: `rag eval retrieval --gate` fails when Recall@5 or MRR drops more than 0.02 below `eval/baseline.json`; `--update-baseline` records a new baseline. A `retrieval-gate` CI job runs it on every push and pull request, with the embedding model cached. See [ADR 0005](docs/adr/0005-evidence-labels-and-retrieval-gate.md).
- Golden set v2 (`eval/golden_qa.yaml`): 70 questions labeled by evidence quotes, including 25 on the two PDFs and 15 unanswerable questions.
- Evaluation settings `RAG__EVALUATION__GOLDEN_PATH`, `CORPUS_PATH`, `BASELINE_PATH` and `RESULTS_DIR`.
- Web search MCP server: `rag serve mcp web` serves a `web_search` tool that returns `{title, url, snippet, published}` results. It uses Tavily when `TAVILY_API_KEY` is set and ddgs otherwise, falls back to ddgs on Tavily rate-limit and quota errors, and caches results in memory for an hour. Setup in [docs/mcp-web.md](docs/mcp-web.md).
- `[web_search]` settings: `TAVILY_API_KEY` (or `RAG__WEB_SEARCH__TAVILY_API_KEY`), `RAG__WEB_SEARCH__TIMEOUT_SECONDS`, `MAX_RESULTS`, `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES`.
- `rag_system.llm.chat`: LangChain chat models for Gemini, OpenAI-compatible servers (Groq by default), Ollama and a scripted fake, chosen per role (agent, rewriter, judge) with `RAG__LLM__AGENT_MODEL`, `RAG__LLM__REWRITER_MODEL` and `RAG__LLM__JUDGE_MODEL`. See [ADR 0013](docs/adr/0013-chat-models-with-fallbacks.md).
- A fallback chain for the chat models (`RAG__LLM__FALLBACK_MODELS`, default `openai_compatible:openai/gpt-oss-120b`) for rate limits, server errors, timeouts, lost connections and rejected keys.
- Per-provider rate limits (`RAG__LLM__GEMINI_REQUESTS_PER_MINUTE` and two more), an explicit request timeout and retry count.
- Token usage and cost estimates per model call (`UsageTracker`, list prices in `rag_system/llm/pricing.yaml`).
- `rag llm ping`: sends one prompt through each role's models and shows which model answered.
- `GROQ_API_KEY` (or `RAG__LLM__OPENAI_COMPATIBLE_API_KEY`) for the fallback provider.
- `FakeChatModel`, a scripted chat model with tool calls, for tests.

- Typed settings in `rag_system/settings/`, one module per section, built on pydantic-settings. Values come from `RAG__<SECTION>__<FIELD>` environment variables, the older names (`GEMINI_API_KEY`, `API_KEY`, `PORT` ...), `.env`, `config.yaml` and code defaults, in that order. Invalid values stop startup with a message that names the setting. See [ADR 0003](docs/adr/0003-typed-settings-and-cli.md).
- The `rag` command line tool: `rag config show` (secrets masked), `rag serve api` and `rag serve mcp NAME`, plus placeholders that name the task that builds each later command.
- Empty `rag_system/tools/` and `rag_system/mcp_servers/` packages that document the MCP server convention.
- Wave 1 dependencies: mcp 2.4.1, sqlglot, ddgs, langchain-core, langchain-google-genai 4.6.1, langchain-openai, langchain-ollama, and respx for tests.

- `uv.lock` pins the exact version of every dependency for every platform. Install with `uv sync`. See [ADR 0002](docs/adr/0002-uv-lockfile-and-cpu-torch.md).
- A `dev` dependency group (pytest, pytest-asyncio, pytest-cov, ruff, mypy, pre-commit and type stubs) and `.python-version` (Python 3.12).
- `.dockerignore`, so `.env`, virtual environments, `chroma_db/`, logs, SQLite files, `.git` and caches never enter a Docker build.
- `.gitattributes`: text files are stored with LF line endings; PDF, DOCX, SQLite and image files are marked binary.
- pre-commit hooks for ruff, ruff-format and gitleaks (`uv run pre-commit install`).
- CI jobs for `ruff format --check` and `mypy`. The Docker job plants a fake `.env`, fails if it reaches the image, checks that the app imports inside the image, and reports the image size. The test job shows the test count and coverage on the run's summary page.
- Tests for repo hygiene, the CI workflow and the Chroma vector store.
- This changelog and an index of architecture decision records in [docs/adr/](docs/adr/README.md).

### Changed

- The API key is compared in constant time.
- The rate limit counts per API key, or per client IP without a valid key (wrong keys count against the IP), uses token buckets, and keeps at most `api.rate_limit_max_clients` (10,000) clients in memory. 429 responses carry `Retry-After`.
- CORS allows only `api.cors_origins` (default: none) instead of every origin.
- `/query`, `/chat`, `/upload` and `/health` are deprecated aliases of the `/v1` routes until Task 16.
- Upload parsing and indexing run in worker threads instead of blocking the event loop.
- The Streamlit UI uses the `/v1` routes, keeps a session ID per browser tab, and shows error messages with their request ID.
- `ManagerAgent.answer_question` takes an optional `session_id`.
- `eval/run_eval.py` is now a thin wrapper around `rag eval retrieval` (plus the optional Ragas step); it no longer reads `chroma_db/` or overwrites `eval/results.md`.
- RRF ties are broken by chunk ID, so fused rankings no longer depend on input order.
- The README's retrieval table is re-measured with `rag eval retrieval --matrix` on the 70-question golden set.
- The coverage floor is 93% (`fail_under`), up from 82%.

- `.env.example` documents every setting, one block per section, and leaves secrets empty. `config.yaml` is now an optional override file and is empty in the repository; its old values are the code defaults, so behavior is unchanged.
- Logging setup reads level, folder, rotation, retention and JSON output from the settings. The old `logging` section of `config.yaml` was never read.
- `similarity_threshold` has one default, 0.3, used by the manager and by `create_vector_store`.
- The strict mypy list covers every package that later tasks create.

- CI runs on pushes and pull requests to `master` (and `main`), with uv and its cache. It used to watch only `main`, which this repository doesn't have, so it never ran.
- The Dockerfile installs from `uv.lock` with uv 0.14.0, keeps uv's download cache out of the image with a cache mount, and no longer installs `build-essential`.
- PyTorch comes from the PyTorch CPU-only index on every platform, so Linux installs no longer pull CUDA libraries.
- Dependencies moved to their latest compatible versions, for example FastAPI 0.115 → 0.170, Starlette 0.38 → 1.11, pydantic 2.9 → 2.14, sentence-transformers 3.0 → 6.3, numpy 1.26 → 2.6, pytest 8.3 → 9.2 and ruff 0.8 → 0.17.
- The code is formatted with `ruff format` and passes ruff's default rule set and `mypy`.
- The test suite enforces a coverage floor of 82% (`fail_under` in `pyproject.toml`).
- README and CONTRIBUTING use uv commands and the real repository URL.

### Fixed

- All API users shared one conversation memory, so one user's questions reached other users' prompts.
- The rate limiter's memory grew with every new client IP and never shrank.
- Uploaded filenames were stored in chunk metadata as sent by the client; they are now cleaned.
- The retrieval eval's labels: 17 of 30 chunk-ID labels pointed at the wrong chunk after chunking changed.

- `pyproject.toml` uses the `setuptools.build_meta` build backend. The old `setuptools.backends.legacy:build` doesn't exist, so the package couldn't be built.
- The README's retrieval table compared dense search on one chunking strategy with hybrid search on another. It now compares both on the same chunking, and the "+57% Recall@1" claim is gone.
- The deprecated `HTTP_422_UNPROCESSABLE_ENTITY` status constant is replaced with `HTTP_422_UNPROCESSABLE_CONTENT`.

### Removed

- `data/climate_overview.txt` and `data/renewable_energy.txt`, near-duplicates of files in `docs/sample_documents/`.
- `eval/results.md`, the old evaluation report; runs go to `eval/results/`.
- `eval/run_eval.py`'s `--k` and `--collection` options, which read the persistent index.
- The API module globals `_manager`, `_API_KEY`, `_RATE_LIMIT`, `_rate_buckets`, `_check_api_key`, `_check_rate_limit` and `_sse_stream` (internal; `create_app` replaces them).

- `rag_system/utils/config.py` (`load_config`) and the direct dependency on `python-dotenv`; pydantic-settings reads `.env` itself.
- `GEMINI_MODEL` from `.env.example`. No code ever read it.

- `requirements.txt`. `pyproject.toml` and `uv.lock` replace it.

### Security

- Conversations are separated per session, so users no longer see each other's questions in their prompts (see Fixed).
- Uploads are checked by size, extension and file signature before parsing, and DOCX files by their unpacked size, which refuses zip bombs.
- API error messages never echo the request's input or an exception's text.

- Secrets are `SecretStr` and masked in `repr`, logs and `rag config show`. A secret in `config.yaml`, which is committed, is refused. Settings errors never print the rejected values, and CLI tracebacks don't print local variables.
- Tests never read the developer's `.env`.

- Locally built Docker images can no longer contain `.env`.
- A gitleaks scan of the full git history (20 commits) found no leaked secrets.
- `render.yaml` and `docs/deployment.md` now warn that the legacy Blueprint exposes unauthenticated internal services and must not be deployed.

[Unreleased]: https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System/commits/master
