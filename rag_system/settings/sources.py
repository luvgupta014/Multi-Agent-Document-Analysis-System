"""Settings sources that pydantic-settings doesn't provide. Only the integrator edits this.

- ``EnvAliasSource`` reads the legacy names that fields list with ``EnvAlias``.
  pydantic-settings only looks up aliases of top-level fields, and every field here
  lives inside a section.
- ``ConfigYamlSource`` reads ``config.yaml`` and refuses secrets, because that file is
  committed to git.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsError,
    YamlConfigSettingsSource,
)

from rag_system.settings.base import env_aliases, is_secret


def iter_section_fields(
    settings_cls: type[BaseSettings],
) -> Iterator[tuple[str, str, FieldInfo]]:
    """Yield ``(section, field name, field)`` for every field of every section."""
    for section, section_field in settings_cls.model_fields.items():
        model = section_field.annotation
        if isinstance(model, type) and issubclass(model, BaseModel):
            for name, field in model.model_fields.items():
                yield section, name, field


class EnvAliasSource(PydanticBaseSettingsSource):
    """Values for fields that accept extra environment names, such as ``GEMINI_API_KEY``.

    The first listed name that has a non-empty value wins. Names are matched without
    regard to case, like the rest of the settings.
    """

    def __init__(self, settings_cls: type[BaseSettings], variables: Mapping[str, str | None]):
        super().__init__(settings_cls)
        self._variables = {name.lower(): value for name, value in variables.items() if value}

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        # Required by the base class; __call__ reads whole sections instead.
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        found: dict[str, dict[str, str]] = {}
        for section, name, field in iter_section_fields(self.settings_cls):
            for alias in env_aliases(field):
                value = self._variables.get(alias.lower())
                if value:
                    found.setdefault(section, {})[name] = value
                    break
        return found


class ConfigYamlSource(YamlConfigSettingsSource):
    """``config.yaml`` from the working directory. A missing or empty file sets nothing."""

    def __call__(self) -> dict[str, Any]:
        secrets = {
            f"{section}.{name}"
            for section, name, field in iter_section_fields(self.settings_cls)
            if is_secret(field)
        }
        found = sorted(
            f"{section}.{name}"
            for section, values in self.yaml_data.items()
            if isinstance(values, dict)
            for name in values
            if f"{section}.{name}" in secrets
        )
        if found:
            raise SettingsError(
                f"{self.yaml_file_path} must not contain secrets ({', '.join(found)}): it is "
                "committed to git. Set them as environment variables or in .env instead."
            )
        return super().__call__()
