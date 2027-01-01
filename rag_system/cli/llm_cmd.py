"""`rag llm`: check the chat models. Owner: Task 13."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Literal

import typer
from pydantic_settings import SettingsError

from rag_system.settings import get_settings

if TYPE_CHECKING:
    from rag_system.llm.chat import ChatModelChain, ChatRole, UsageTracker

app = typer.Typer(help="Check the configured chat models.", no_args_is_help=True)

PING_PROMPT = "Reply with the single word: pong"


def _answer_text(tracker: UsageTracker) -> str:
    call = tracker.answered_by
    text = call.reply.text if call is not None and call.reply is not None else ""
    text = " ".join(text.split())
    return text if len(text) <= 200 else text[:197] + "..."


def _report(chain: ChatModelChain, tracker: UsageTracker, roles: Sequence[str]) -> bool:
    """Print one line per model in the chain. True if some model answered."""
    from rag_system.llm.chat import short_error

    typer.echo(f"\n{', '.join(roles)}: {' -> '.join(str(spec) for spec in chain.specs)}")
    width = max(len(str(spec)) for spec in chain.specs)
    calls = {call.label: call for call in tracker.calls}
    skipped = {str(s.spec): s.reason for s in chain.skipped}
    for spec in chain.specs:
        name = str(spec)
        call = calls.get(name)
        if name in skipped:
            status = f"skipped  {skipped[name]}"
        elif call is None:
            status = "not needed"
        elif call.error is not None:
            status = f"failed   {call.seconds:.2f} s  {short_error(call.error)}"
        else:
            cost = "no price known" if call.cost_usd is None else f"${call.cost_usd:.6f}"
            status = (
                f"ok       {call.seconds:.2f} s  {call.input_tokens} in / "
                f"{call.output_tokens} out tokens, {cost} at list price"
            )
        typer.echo(f"  {name:<{width}}  {status}")

    answered = tracker.answered_by
    if answered is None:
        typer.echo("  no model answered")
        return False
    position = next(i for i, spec in enumerate(chain.specs) if str(spec) == answered.label)
    which = "the role's own model" if position == 0 else f"fallback {position}"
    typer.echo(f"  answered by {answered.label} ({which}): {_answer_text(tracker)}")
    return True


@app.command("ping")
def ping(
    role: Annotated[
        Literal["agent", "rewriter", "judge"] | None,
        typer.Option(help="Ping only this role. Default: every role."),
    ] = None,
    prompt: Annotated[str, typer.Option(help="What to send.")] = PING_PROMPT,
) -> None:
    """Send one short prompt to each role's models and show which model answered.

    Roles that use the same models share one request. Each model in a role's chain is
    listed: ok, failed (and why), skipped (no key) or not needed (an earlier model
    answered). Exits with code 1 if some role got no answer.
    """
    from rag_system.llm.chat import (
        CHAT_ROLES,
        UsageTracker,
        build_chain,
        chain_specs,
        short_error,
    )

    try:
        settings = get_settings()
    except SettingsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None

    roles: list[ChatRole] = [role] if role is not None else list(CHAT_ROLES)
    groups: dict[str, list[ChatRole]] = {}
    for name in roles:
        key = ",".join(str(spec) for spec in chain_specs(settings.llm, name))
        groups.setdefault(key, []).append(name)

    all_answered = True
    for names in groups.values():
        chain = build_chain(settings, names[0], log_errors=False)
        tracker = UsageTracker()
        failure: Exception | None = None
        if chain.links:
            try:
                chain.model.invoke(prompt, config={"callbacks": [tracker]})
            except Exception as exc:  # noqa: BLE001 - a ping reports every failure, never crashes
                failure = exc
        answered = _report(chain, tracker, names)
        if not chain.links:
            typer.echo(f"  {chain.no_model_message()}")
        elif not answered and failure is not None and not tracker.calls:
            typer.echo(f"  {short_error(failure)}")
        all_answered &= answered

    if not all_answered:
        raise typer.Exit(code=1)
