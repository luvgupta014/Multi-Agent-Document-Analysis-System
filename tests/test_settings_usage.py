"""The code reads its configuration through `rag_system.settings` and nowhere else."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from rag_system.llm.base import BaseLLM
from rag_system.settings import Settings
from rag_system.settings.observability import ObservabilitySettings
from rag_system.settings.retrieval import RetrievalSettings

ROOT = Path(__file__).resolve().parent.parent

# Reading configuration directly. Writing os.environ (for a library) is not flagged.
DIRECT_READ = re.compile(r"os\.getenv\(|os\.environ\.get\(|load_dotenv|load_config\(")


def _python_files_that_must_use_settings() -> list[Path]:
    files = [*ROOT.glob("run_*.py"), ROOT / "setup_knowledge_base.py", *ROOT.glob("eval/**/*.py")]
    for path in (ROOT / "rag_system").rglob("*.py"):
        # The settings package is where the environment is read. ui/app.py isn't listed:
        # the Streamlit UI keeps os.getenv so it can deploy on its own (PARALLEL.md, S1).
        if path.relative_to(ROOT / "rag_system").parts[0] != "settings":
            files.append(path)
    return sorted(files)


def test_no_direct_environment_or_config_file_reads() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
        for path in _python_files_that_must_use_settings()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if DIRECT_READ.search(line)
    ]

    assert not offenders, "Read configuration with rag_system.settings.get_settings():\n" + (
        "\n".join(offenders)
    )


def test_load_config_is_gone() -> None:
    assert importlib.util.find_spec("rag_system.utils.config") is None


def test_one_similarity_threshold_default_for_store_and_manager() -> None:
    from rag_system.agents.manager import ManagerAgent
    from rag_system.knowledge_base.base_store import create_vector_store

    default = Settings().retrieval.similarity_threshold
    assert default == 0.3

    with patch("rag_system.knowledge_base.vector_store.VectorStore") as store_cls:
        create_vector_store()
    assert store_cls.call_args.kwargs["similarity_threshold"] == default

    manager = ManagerAgent(mcp_url="http://localhost:9999", llm=MagicMock(spec=BaseLLM))
    assert manager.similarity_threshold == default


def test_manager_and_vector_store_follow_passed_settings() -> None:
    from rag_system.agents.manager import ManagerAgent
    from rag_system.knowledge_base.base_store import create_vector_store

    settings = Settings(retrieval=RetrievalSettings(top_k=8, similarity_threshold=0.5))

    with patch("rag_system.knowledge_base.vector_store.VectorStore") as store_cls:
        create_vector_store(settings)
    manager = ManagerAgent(
        mcp_url="http://localhost:9999", llm=MagicMock(spec=BaseLLM), settings=settings
    )

    assert store_cls.call_args.kwargs["similarity_threshold"] == 0.5
    assert manager.similarity_threshold == 0.5
    assert manager.default_top_k == 8


@pytest.mark.parametrize(
    ("values", "url"),
    [
        ({}, "http://localhost:8000"),  # listens on 0.0.0.0, so clients use localhost
        ({"bus_host": "bus", "bus_port": 9000}, "http://bus:9000"),
        ({"bus_host": "bus", "bus_url": "http://elsewhere:1234"}, "http://elsewhere:1234"),
    ],
)
def test_bus_client_url_follows_the_old_rules(values: dict[str, object], url: str) -> None:
    from rag_system.settings.legacy import LegacySettings

    assert LegacySettings.model_validate(values).bus_client_url() == url


@pytest.fixture
def restore_loguru() -> Iterator[None]:
    yield
    logger.remove()
    logger.add(sys.stderr)


def test_logging_setup_reads_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], restore_loguru: None
) -> None:
    from rag_system.utils.logging_config import setup_logging

    log_dir = tmp_path / "custom-logs"
    settings = Settings(observability=ObservabilitySettings(log_dir=log_dir, log_level="WARNING"))

    setup_logging("svc", settings)
    logger.info("info-line-hidden-on-console")
    logger.warning("warning-line-shown")
    logger.remove()  # flushes the queued file sinks and closes the files

    console = capsys.readouterr().err
    assert "warning-line-shown" in console
    assert "info-line-hidden-on-console" not in console
    # The file sink keeps DEBUG and above whatever the console level is.
    assert "info-line-hidden-on-console" in (log_dir / "svc.log").read_text(encoding="utf-8")
    assert (log_dir / "svc_errors.log").exists()


def test_tracer_reads_langfuse_keys_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from rag_system.utils.tracing import Tracer

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-from-env")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-from-env")
    fake_langfuse = ModuleType("langfuse")
    fake_langfuse.Langfuse = MagicMock()  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"langfuse": fake_langfuse}):
        tracer = Tracer(enabled=True)

    assert tracer.enabled is True
    fake_langfuse.Langfuse.assert_called_once_with(  # type: ignore[attr-defined]
        public_key="pk-from-env", secret_key="sk-from-env", host="https://cloud.langfuse.com"
    )


def test_llm_factory_reads_provider_and_key_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_system.llm.factory import create_llm
    from rag_system.llm.gemini import GeminiLLM

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-from-env")
    monkeypatch.setenv("RAG__LLM__MODEL_NAME", "gemini-test-model")

    with (
        patch("google.generativeai.configure"),
        patch("google.generativeai.GenerativeModel"),
    ):
        llm = create_llm()

    assert isinstance(llm, GeminiLLM)
    assert llm.config.api_key == "gemini-from-env"
    assert llm.config.model_name == "gemini-test-model"
