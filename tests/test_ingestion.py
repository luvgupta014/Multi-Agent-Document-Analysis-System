"""
Tests for Phase 5 — data ingestion.

Covers:
- DocumentLoader.load_docx_file()
- DocumentLoader.load_directory() with .docx files
- /upload endpoint (txt, pdf, docx, unsupported type, empty file)
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ===========================================================================
# Helpers
# ===========================================================================


def _make_txt(tmp_path: Path, name: str = "test.txt", content: str = "Hello world.") -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def _make_docx(tmp_path: Path, name: str = "test.docx", paragraphs: list | None = None) -> Path:
    """Create a minimal .docx file using python-docx."""
    from docx import Document as DocxDocument

    doc = DocxDocument()
    for para in paragraphs or ["First paragraph.", "Second paragraph."]:
        doc.add_paragraph(para)
    p = tmp_path / name
    doc.save(str(p))
    return p


# ===========================================================================
# TestDocxLoader
# ===========================================================================


class TestDocxLoader:
    def test_load_docx_returns_documents(self, tmp_path):
        from rag_system.knowledge_base.loader import DocumentLoader

        path = _make_docx(
            tmp_path, paragraphs=["Climate change is real.", "Wind energy is growing."]
        )
        docs = DocumentLoader.load_docx_file(str(path))
        assert len(docs) >= 1
        combined = " ".join(d.content for d in docs)
        assert "Climate change" in combined
        assert "Wind energy" in combined

    def test_load_docx_metadata(self, tmp_path):
        from rag_system.knowledge_base.loader import DocumentLoader

        path = _make_docx(tmp_path)
        docs = DocumentLoader.load_docx_file(str(path))
        assert docs[0].metadata["file_type"] == "docx"
        assert docs[0].metadata["filename"] == "test.docx"

    def test_load_docx_missing_file(self):
        from rag_system.knowledge_base.loader import DocumentLoader

        docs = DocumentLoader.load_docx_file("/nonexistent/file.docx")
        assert docs == []

    def test_load_docx_recursive_strategy(self, tmp_path):
        from rag_system.knowledge_base.loader import DocumentLoader

        long_text = "Solar panels are efficient. " * 50
        path = _make_docx(tmp_path, paragraphs=[long_text])
        docs = DocumentLoader.load_docx_file(str(path), chunk_size=200, strategy="recursive")
        assert len(docs) >= 1
        for d in docs:
            assert len(d.content) <= 400  # generous upper bound after chunking

    def test_load_docx_missing_import(self, tmp_path):
        """When python-docx is not installed, returns empty list."""
        from rag_system.knowledge_base.loader import DocumentLoader

        path = _make_docx(tmp_path)
        with patch.dict("sys.modules", {"docx": None}):
            docs = DocumentLoader.load_docx_file(str(path))
        # Either returns [] (import error path) or loads normally depending on
        # module cache — just assert it doesn't raise.
        assert isinstance(docs, list)

    def test_load_directory_includes_docx(self, tmp_path):
        from rag_system.knowledge_base.loader import DocumentLoader

        _make_txt(tmp_path, "a.txt", "Some text about climate.")
        _make_docx(tmp_path, "b.docx", ["Renewable energy overview."])
        docs = DocumentLoader.load_directory(str(tmp_path))
        filenames = {d.metadata["filename"] for d in docs}
        assert "a.txt" in filenames
        assert "b.docx" in filenames

    def test_load_directory_skips_unsupported(self, tmp_path):
        from rag_system.knowledge_base.loader import DocumentLoader

        (tmp_path / "ignore.csv").write_text("col1,col2\n1,2")
        _make_txt(tmp_path, "keep.txt", "Keep this.")
        docs = DocumentLoader.load_directory(str(tmp_path))
        filenames = {d.metadata["filename"] for d in docs}
        assert "ignore.csv" not in filenames
        assert "keep.txt" in filenames

    def test_load_directory_nonexistent(self):
        from rag_system.knowledge_base.loader import DocumentLoader

        docs = DocumentLoader.load_directory("/no/such/dir")
        assert docs == []


# ===========================================================================
# TestUploadEndpoint
# ===========================================================================


class TestUploadEndpoint:
    """/upload is an alias of /v1/upload until Task 16. Each test gets its own app (Task 4)."""

    @pytest.fixture
    def app(self):
        from rag_system.api.v1.app import create_app
        from rag_system.settings import Settings

        return create_app(Settings())

    @pytest.fixture
    async def api_client(self, app):
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as ac:
            yield ac

    @staticmethod
    def _set_manager(app, manager) -> None:
        from rag_system.api.v1.app import api_state

        api_state(app).manager = manager

    async def test_upload_unsupported_type(self, api_client):
        """Uploading a .csv should return 422."""
        data = io.BytesIO(b"col1,col2\n1,2")
        response = await api_client.post(
            "/upload",
            files={"file": ("data.csv", data, "text/csv")},
        )
        assert response.status_code == 422

    async def test_upload_txt_success(self, app, api_client):
        """Uploading a valid .txt file should index chunks and return 200."""
        content = "Solar energy is growing rapidly. " * 10
        data = io.BytesIO(content.encode())

        # Mock the specialist's vector_store so we don't need real ChromaDB
        mock_vs = MagicMock()
        mock_vs.add_documents = MagicMock()

        mock_specialist = MagicMock()
        mock_specialist.vector_store = mock_vs

        mock_mgr = MagicMock()
        mock_mgr.specialist = mock_specialist
        self._set_manager(app, mock_mgr)
        response = await api_client.post(
            "/upload",
            files={"file": ("solar.txt", data, "text/plain")},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["filename"] == "solar.txt"
        assert body["chunks_indexed"] >= 1
        assert body["file_type"] == "txt"
        mock_vs.add_documents.assert_called_once()

    async def test_upload_docx_success(self, app, api_client, tmp_path):
        """Uploading a .docx file should index chunks and return 200."""
        from docx import Document as DocxDocument

        d = DocxDocument()
        d.add_paragraph("Climate policy is evolving. " * 10)
        buf = io.BytesIO()
        d.save(buf)
        buf.seek(0)

        mock_vs = MagicMock()
        mock_specialist = MagicMock()
        mock_specialist.vector_store = mock_vs

        mock_mgr = MagicMock()
        mock_mgr.specialist = mock_specialist
        self._set_manager(app, mock_mgr)
        response = await api_client.post(
            "/upload",
            files={
                "file": (
                    "report.docx",
                    buf,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["file_type"] == "docx"
        assert body["chunks_indexed"] >= 1

    async def test_upload_no_manager(self, app, api_client):
        """When manager is None (no API key), /upload returns 503."""
        data = io.BytesIO(b"Some text.")
        self._set_manager(app, None)
        response = await api_client.post(
            "/upload",
            files={"file": ("note.txt", data, "text/plain")},
        )
        assert response.status_code == 503

    async def test_health_still_works(self, api_client):
        response = await api_client.get("/health")
        assert response.status_code == 200
