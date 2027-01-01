# Architecture decision records

An architecture decision record (ADR) is a short note about one decision that is hard to reverse: what we chose, what else we considered, and what follows from it. ADRs are never rewritten after they are accepted. When a decision changes, a new ADR supersedes the old one, and the old one's status says so.

## Index

| ADR | Decision | Status | Task |
|---|---|---|---|
| [0002](0002-uv-lockfile-and-cpu-torch.md) | Manage dependencies with uv and a committed lockfile; install PyTorch from the CPU-only index | Accepted | 2 |
| [0003](0003-typed-settings-and-cli.md) | One typed settings package read in a fixed order (environment, `.env`, `config.yaml`, defaults), secrets never from `config.yaml`, and one `rag` CLI | Accepted | 3 |
| [0004](0004-versioned-api-contract.md) | Version the API under `/v1` with one error shape, request IDs and session IDs | Accepted | 4 |
| [0005](0005-evidence-labels-and-retrieval-gate.md) | Label the golden set with evidence quotes and gate Recall@5 and MRR against a committed baseline in CI | Accepted | 5 |
| [0013](0013-chat-models-with-fallbacks.md) | LangChain chat models with a fallback chain, one error rule and per-provider rate limits | Accepted | 13 |

## Naming

Files are named `00NN-<slug>.md`, where `NN` is the number of the task that made the decision, so tasks that run in parallel never pick the same number. Add a row to the index above for every new ADR.

## Template

```markdown
# NNNN. <Decision in a few words>

- **Status:** Proposed | Accepted | Superseded by [NNNN](NNNN-slug.md)
- **Date:** YYYY-MM-DD
- **Task:** NN

## Context

What problem forces a decision now? Include the facts and numbers that matter.

## Decision

What we chose, stated so that someone could check whether the code follows it.

## Alternatives considered

Each option we rejected, and why.

## Consequences

What gets easier, what gets harder, and what later work this commits us to.
```
