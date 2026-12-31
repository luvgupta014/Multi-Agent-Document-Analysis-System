# Contributing

Thanks for contributing to the Multi-Agent Document Analysis System.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once, then:

```bash
git clone https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System
cd Multi-Agent-Document-Analysis-System

uv sync                       # .venv with Python 3.12 and the exact versions in uv.lock
uv run pre-commit install     # git hooks: ruff, ruff-format and gitleaks before each commit
cp .env.example .env          # add your GEMINI_API_KEY
```

`uv run <command>` runs a command inside the project environment, so you don't need to activate it.

## Running Locally

```bash
# 1. Index documents
uv run python setup_knowledge_base.py

# 2. Start services
uv run python run_mcp_server.py
uv run python run_specialist.py
uv run python run_manager.py          # interactive CLI
# OR
uv run python run_api.py              # REST API on :8002
uv run streamlit run ui/app.py        # Streamlit UI on :8501
```

## Checks

CI runs the same four checks on every push and pull request. Run them before you push:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

`pytest --cov` fails if coverage drops below `fail_under` in `pyproject.toml`.

The pre-commit hooks fix lint and formatting issues where they can and stop the commit so you can review the changes. To run them on every file: `uv run pre-commit run --all-files`.

## Dependencies

`pyproject.toml` lists the dependencies, and `uv.lock` pins the exact versions. Commit both.

```bash
uv add <package>            # a runtime dependency
uv add --dev <package>      # a development tool
uv lock --upgrade-package <package>   # upgrade one package
```

Never edit `uv.lock` by hand. CI runs `uv sync --locked`, which fails if `uv.lock` is out of date with `pyproject.toml`.

## Project Layout

```text
rag_system/
├── agents/           # Manager, Document/SQL/Web specialists, ConversationMemory
├── api/              # FastAPI REST & SSE server, auth, rate limit, /upload
├── knowledge_base/   # DocumentLoader (txt/pdf/docx), ChromaVectorStore, HybridRetriever
├── llm/              # BaseLLM factory + Gemini, OpenAI, Ollama backends
├── mcp_server/       # FastAPI MCP server, Pydantic models, registry
└── utils/            # Logging, metrics, prompt-injection filter, Langfuse tracer
ui/                   # Streamlit chat frontend
eval/                 # 30-question golden QA set and evaluation runner
tests/                # Unit and integration tests
docs/adr/             # Architecture decision records
.github/workflows/    # CI: lint, type check, tests with coverage, Docker build
```

## Code Style

- Keep functions small and readable. Read configuration with `get_settings()` from `rag_system.settings`, never `os.getenv`; add new settings to the right module in `rag_system/settings/` and document them in `.env.example`.
- Ruff sets the style (line length 100). Let `uv run ruff format .` handle formatting.
- New packages get full type hints; add them to the strict `[[tool.mypy.overrides]]` list in `pyproject.toml`.
- Add tests under `tests/` for new features or bug fixes. Tests must not call real LLM APIs or the network.
- Never commit `.env` or API keys. The gitleaks hook blocks commits that contain secrets.

## Submitting a PR

1. Create a branch from `master`: `git checkout -b feature/your-feature master`
2. Make changes and add tests
3. Check that the four commands under [Checks](#checks) pass
4. Push and open a pull request against `master`
5. Add a line under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md)
