# 0002. Manage dependencies with uv and a committed lockfile; take PyTorch from the CPU-only index

- **Status:** Accepted
- **Date:** 2027-01-01
- **Task:** 2

## Context

Before this decision, installs were not reproducible:

- `requirements.txt` pinned the direct dependencies only. Their own dependencies (transitive dependencies) floated, so two installs on different days could differ.
- The pins had drifted from the environment the tests actually passed in. The file pinned `chromadb==0.5.0`, while the working virtual environment had chromadb 1.5.9.
- `pyproject.toml` named a build backend that doesn't exist (`setuptools.backends.legacy:build`), so the project couldn't be built or installed as a package.
- On Linux, the default PyTorch wheel from PyPI pulls in NVIDIA's CUDA libraries as extra packages. CI runners and the Docker image have no GPU, so that is a large download that is never used.
- The plan runs several AI sessions at once, each in its own git worktree with its own virtual environment. Every environment must get the same versions, quickly.

## Decision

1. **uv manages the project.** `pyproject.toml` is the only list of dependencies, with lower bounds. `uv.lock` is committed and pins the exact version and file hashes of every package, direct and transitive, for every platform.
2. **Every install uses the lockfile.** Developers run `uv sync`. CI and the Dockerfile run `uv sync --locked`, which fails if `uv.lock` is out of date with `pyproject.toml`.
3. **Dev tools live in a dependency group.** `[dependency-groups] dev` holds pytest, pytest-asyncio, pytest-cov, ruff, mypy, pre-commit and type stubs. `uv sync` installs it by default; the Docker image skips it with `--no-dev`.
4. **PyTorch comes from `https://download.pytorch.org/whl/cpu`.** `[tool.uv.sources]` maps `torch` to that index, and `explicit = true` means no other package is taken from it.
5. **Versions of the tools are pinned:** Python 3.12 (`requires-python = "==3.12.*"` and `.python-version`), uv 0.14.0 in CI and in the Dockerfile, and ruff 0.17.8 in both the dev group and the pre-commit hook.
6. **The build backend is `setuptools.build_meta`.**

## Alternatives considered

- **Keep `requirements.txt` with exact pins.** This is what drifted. It doesn't pin transitive dependencies, and nothing checks that it matches `pyproject.toml`.
- **pip-tools (`pip-compile` to a hashed `requirements.txt`).** It pins everything, but each lock is for one platform, it needs a second tool next to pip, and installs are slower.
- **Poetry.** It has a cross-platform lockfile too, but its installs are slower than uv's, and the plan chose uv for fast CI.
- **The default PyPI torch.** Simpler configuration, but the CUDA downloads on every Linux install for no benefit.
- **Remove torch now.** The embeddings still need sentence-transformers, which needs torch. Task 8 moves the embeddings to ONNX Runtime and takes torch out of the main install.

## Consequences

- Every machine, CI job and image gets the same 162 packages. A fresh install from a warm uv cache took 28 s on the dev machine.
- Upgrades are deliberate: `uv lock --upgrade-package <name>` for one package, `uv lock --upgrade` for all. Moving to uv resolved every package to its latest compatible version at once (for example FastAPI 0.115 → 0.170 and sentence-transformers 3.0 → 6.3). The full test suite passed after the upgrade.
- Contributors need uv installed.
- `uv.lock` (about 2,500 lines) changes whenever dependencies change. Never edit it by hand. On a merge conflict, take one side and run `uv lock` again.
- The CPU-only PyTorch is used everywhere, including on machines with a GPU. That is fine until the optional fine-tuning task (Task 28), which decides its own training setup.
- Upgrading uv means changing CI, the Dockerfile and the lockfile together. A test checks that CI and the Dockerfile use the same uv version.
