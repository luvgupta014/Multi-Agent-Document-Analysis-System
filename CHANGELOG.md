# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `uv.lock` pins the exact version of every dependency for every platform. Install with `uv sync`. See [ADR 0002](docs/adr/0002-uv-lockfile-and-cpu-torch.md).
- A `dev` dependency group (pytest, pytest-asyncio, pytest-cov, ruff, mypy, pre-commit and type stubs) and `.python-version` (Python 3.12).
- `.dockerignore`, so `.env`, virtual environments, `chroma_db/`, logs, SQLite files, `.git` and caches never enter a Docker build.
- `.gitattributes`: text files are stored with LF line endings; PDF, DOCX, SQLite and image files are marked binary.
- pre-commit hooks for ruff, ruff-format and gitleaks (`uv run pre-commit install`).
- CI jobs for `ruff format --check` and `mypy`. The Docker job plants a fake `.env`, fails if it reaches the image, checks that the app imports inside the image, and reports the image size. The test job shows the test count and coverage on the run's summary page.
- Tests for repo hygiene, the CI workflow and the Chroma vector store.
- This changelog and an index of architecture decision records in [docs/adr/](docs/adr/README.md).

### Changed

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

- `requirements.txt`. `pyproject.toml` and `uv.lock` replace it.

### Security

- Locally built Docker images can no longer contain `.env`.
- A gitleaks scan of the full git history (20 commits) found no leaked secrets.
- `render.yaml` and `docs/deployment.md` now warn that the legacy Blueprint exposes unauthenticated internal services and must not be deployed.

[Unreleased]: https://github.com/luvgupta014/Multi-Agent-Document-Analysis-System/commits/master
