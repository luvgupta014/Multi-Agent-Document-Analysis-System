# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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

- `pyproject.toml` uses the `setuptools.build_meta` build backend. The old `setuptools.backends.legacy:build` doesn't exist, so the package couldn't be built.
- The README's retrieval table compared dense search on one chunking strategy with hybrid search on another. It now compares both on the same chunking, and the "+57% Recall@1" claim is gone.
- The deprecated `HTTP_422_UNPROCESSABLE_ENTITY` status constant is replaced with `HTTP_422_UNPROCESSABLE_CONTENT`.

### Removed

- `rag_system/utils/config.py` (`load_config`) and the direct dependency on `python-dotenv`; pydantic-settings reads `.env` itself.
- `GEMINI_MODEL` from `.env.example`. No code ever read it.

- `requirements.txt`. `pyproject.toml` and `uv.lock` replace it.

### Security

- Secrets are `SecretStr` and masked in `repr`, logs and `rag config show`. A secret in `config.yaml`, which is committed, is refused. Settings errors never print the rejected values, and CLI tracebacks don't print local variables.
- Tests never read the developer's `.env`.

- Locally built Docker images can no longer contain `.env`.
- A gitleaks scan of the full git history (20 commits) found no leaked secrets.
- `render.yaml` and `docs/deployment.md` now warn that the legacy Blueprint exposes unauthenticated internal services and must not be deployed.

[Unreleased]: https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System/commits/master
