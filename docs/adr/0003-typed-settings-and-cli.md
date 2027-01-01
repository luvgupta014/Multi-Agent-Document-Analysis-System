# 0003. Typed settings in one package, read in a fixed order, and one `rag` CLI

- **Status:** Accepted
- **Date:** 2027-01-01
- **Task:** 3

## Context

Configuration was read in many places at once:

- `load_config()` parsed `config.yaml` in 9 places.
- 51 `os.getenv` calls in the services and scripts read environment variables.
- 9 `load_dotenv()` calls loaded `.env` at import time.

That was 13 files in total.

Defaults disagreed. The `similarity_threshold` fallback was 0.0 in `create_vector_store` and 0.3 in the manager. The chunking strategy fallback was `sentence_aware` in one script and `recursive` in the API. Several `config.yaml` keys (`logging.*`, `chunk_overlap`, `file_pattern`) were never read, and nothing was validated. The plan also runs five or more tasks at the same time from Task 4 on, and each of them adds settings and CLI commands. Those additions must not collide in one file.

## Decision

- **One settings package.** All configuration goes through `rag_system.settings.get_settings()`, a cached pydantic-settings object with one module per section in `rag_system/settings/<section>.py`. Sections forbid unknown keys and are read-only.
- **Fixed source order, highest first:**
  1. environment variables named `RAG__<SECTION>__<FIELD>`
  2. legacy environment names that a field lists with `EnvAlias` (`GEMINI_API_KEY`, `PORT`, `KB_CHUNK_SIZE` ...)
  3. the same two kinds of names in `.env`
  4. `config.yaml`
  5. code defaults

  `.env` and `config.yaml` are read from the working directory. Empty values count as unset.
- **Secrets.** Secrets are `SecretStr`. They come from the environment or `.env` only: a secret in `config.yaml` is an error. Errors from `get_settings()` name fields but never print values.
- **Defaults.** Defaults live in the section modules. The committed `config.yaml` sets nothing, and a test keeps it that way.
- **One `rag` command.** It is built with Typer and has one module per command group in `rag_system/cli/`. Each module exposes a Typer `app`. Commands that later tasks build exist from the start as stubs that exit with code 2 and say "planned in Task N".

## Alternatives considered

- **One `settings.py` module (the plan's wording).** Parallel tasks would all edit the same file and conflict on every merge.
- **Keep `config.yaml` as the main source with defaults in it.** Every default would live in two places. A task changing a default in its module would see no effect, because `config.yaml` overrides it.
- **`validation_alias` on nested fields for the legacy names.** pydantic-settings only looks up aliases of top-level fields as environment variables, and aliases on nested fields change which keys `config.yaml` accepts. A small custom source that reads an explicit `EnvAlias` marker is clearer.
- **Read secrets from the environment only, not `.env`.** This would break the owner's setup, where the key lives in the gitignored `.env`. The file that must never hold secrets is the committed `config.yaml`.
- **argparse or Click for the CLI.** Typer builds the CLI from type hints, which matches the typed codebase, and it is already used in the dependency tree. The trade-off is that Typer 0.35 ships its own copy of Click.

## Consequences

- **New code** reads `get_settings()` and never the environment. A test fails on `os.getenv`, `os.environ.get`, `load_dotenv` or `load_config` outside `rag_system/settings/`. The Streamlit UI is exempt, so it can deploy on its own.
- **Every new field is documented** in its `[section]` block of `.env.example`, which a test checks, and appears in `uv run rag config show`.
- **The legacy names keep working** until Task 17 removes the code that needs them, along with `settings/legacy.py`.
- **A typo in a setting name** inside a known section is an error at startup rather than a silently ignored value.
- **Tests never read the developer's `.env`.** `tests/conftest.py` turns it off and empties the settings cache around every test.
