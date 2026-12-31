"""Building blocks for the settings sections. Only the integrator edits this file.

A section module looks like this::

    from typing import Annotated

    from pydantic import Field, SecretStr

    from rag_system.settings.base import EnvAlias, SettingsSection


    class ExampleSettings(SettingsSection):
        # Read from RAG__EXAMPLE__TIMEOUT_SECONDS, .env or config.yaml (example: ...).
        timeout_seconds: float = Field(default=10.0, gt=0)

        # A secret: read from the environment or .env only, never from config.yaml.
        # EXAMPLE_API_KEY is accepted as well as RAG__EXAMPLE__API_KEY.
        api_key: Annotated[SecretStr | None, EnvAlias("EXAMPLE_API_KEY")] = None

Every section is already registered in ``rag_system/settings/__init__.py``. Document each
field in the section's block of ``.env.example``; ``tests/test_settings_docs.py`` checks it.
"""

from __future__ import annotations

from typing import get_args

from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic.fields import FieldInfo


class EnvAlias:
    """Extra environment variable names for one settings field, checked in order.

    Put it in ``Annotated[...]``. The canonical name ``RAG__<SECTION>__<FIELD>`` always
    wins over these names. Use it for names that already exist outside this project
    (``GEMINI_API_KEY``, ``PORT``), not for new settings.
    """

    __slots__ = ("names",)

    def __init__(self, *names: str) -> None:
        if not names:
            raise ValueError("EnvAlias needs at least one name")
        self.names = names

    def __repr__(self) -> str:
        return f"EnvAlias({', '.join(repr(name) for name in self.names)})"


class SettingsSection(BaseModel):
    """Base class for one settings section.

    Unknown keys are errors, so a typo such as ``RAG__RETRIEVAL__TOPK`` fails loudly.
    Instances are read-only.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, use_attribute_docstrings=True)


def env_aliases(field: FieldInfo) -> tuple[str, ...]:
    """The extra environment names a field accepts, in priority order."""
    names: list[str] = []
    for item in field.metadata:
        if isinstance(item, EnvAlias):
            names.extend(item.names)
    return tuple(names)


def is_secret(field: FieldInfo) -> bool:
    """True for ``SecretStr`` fields, which are never read from config.yaml."""
    annotation = field.annotation
    return annotation is SecretStr or SecretStr in get_args(annotation)


def secret_value(secret: SecretStr | None) -> str | None:
    """The plain text of an optional secret. Keep the result out of logs."""
    return secret.get_secret_value() if secret is not None else None
