"""Upload validation: size, extension, file signature and safe filenames."""

from __future__ import annotations

import io
import threading
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from docx import Document as DocxDocument
from fastapi import FastAPI

from rag_system.api.v1.app import create_app
from rag_system.api.v1.uploads import (
    ALLOWED_EXTENSIONS,
    UploadRejected,
    safe_filename,
    validate_upload,
)
from rag_system.settings import Settings
from rag_system.settings.api import APISettings

MB = 1024 * 1024
PDF = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _docx_bytes(text: str = "Climate policy is evolving. " * 10) -> bytes:
    document = DocxDocument()
    document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _rejected(filename: str | None, data: bytes, **kwargs: int) -> UploadRejected:
    with pytest.raises(UploadRejected) as info:
        validate_upload(filename, data, max_bytes=kwargs.pop("max_bytes", 10 * MB), **kwargs)
    return info.value


# ---------------------------------------------------------------------------
# validate_upload
# ---------------------------------------------------------------------------


def test_the_supported_types_are_txt_pdf_and_docx() -> None:
    assert ALLOWED_EXTENSIONS == (".txt", ".pdf", ".docx")


@pytest.mark.parametrize(
    ("filename", "data", "file_type"),
    [
        ("notes.txt", "Solar energy is growing. Ünïcode is fine.".encode(), "txt"),
        ("bom.txt", b"\xef\xbb\xbfText with a byte order mark.", "txt"),
        ("paper.pdf", PDF, "pdf"),
        ("REPORT.PDF", PDF, "pdf"),
        ("report.docx", _docx_bytes(), "docx"),
    ],
)
def test_real_files_pass(filename: str, data: bytes, file_type: str) -> None:
    upload = validate_upload(filename, data, max_bytes=10 * MB)

    assert upload.file_type == file_type
    assert upload.extension == f".{file_type}"
    assert upload.size == len(data)
    assert upload.data == data


def test_files_over_the_limit_are_rejected() -> None:
    error = _rejected("big.txt", b"a" * (MB + 1), max_bytes=MB)

    assert error.status_code == 413
    assert error.code == "file_too_large"


def test_a_file_exactly_at_the_limit_passes() -> None:
    assert validate_upload("ok.txt", b"a" * MB, max_bytes=MB).size == MB


def test_empty_files_are_rejected() -> None:
    error = _rejected("empty.txt", b"")

    assert (error.status_code, error.code) == (422, "empty_file")


@pytest.mark.parametrize("filename", ["data.csv", "setup.exe", "report.pdf.exe", "README", None])
def test_other_extensions_are_rejected(filename: str | None) -> None:
    error = _rejected(filename, b"some bytes")

    assert (error.status_code, error.code) == (422, "unsupported_file_type")


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        ("invoice.pdf", b"MZ\x90\x00\x03\x00\x00\x00 a Windows program"),  # .exe renamed
        ("invoice.pdf", b"Just some text pretending to be a PDF."),
        ("report.docx", PDF),
        ("report.docx", b"PK\x03\x04 but not really a zip file"),
        ("report.docx", _zip_bytes({"hello.txt": b"a zip, but not a Word file"})),
    ],
)
def test_fake_extensions_are_rejected(filename: str, data: bytes) -> None:
    error = _rejected(filename, data)

    assert (error.status_code, error.code) == (422, "file_signature_mismatch")


@pytest.mark.parametrize(
    "data",
    [
        b"MZ\x90\x00\x03\x00\x00\x00\x04\x00",  # binary with NUL bytes
        "café".encode("latin-1"),  # not UTF-8
        b"\xff\xfeU\x00T\x00F\x00-\x001\x006\x00",  # UTF-16
    ],
)
def test_text_files_must_be_utf8_text(data: bytes) -> None:
    error = _rejected("notes.txt", data)

    assert (error.status_code, error.code) == (422, "invalid_text_file")


def test_a_docx_that_unpacks_too_large_is_rejected() -> None:
    # A small zip can unpack to gigabytes (a "zip bomb") and exhaust a 512 MB server.
    data = _zip_bytes(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document>" + b" " * 50_000 + b"</w:document>",
        }
    )
    assert len(data) < 5_000

    error = _rejected("bomb.docx", data, max_unpacked_bytes=20_000)

    assert (error.status_code, error.code) == (422, "file_too_complex")


def test_rejections_carry_the_safe_filename_not_the_raw_one() -> None:
    error = _rejected("../../etc/evil\nname.csv", b"x")

    assert "../" not in error.message
    assert "\n" not in error.message


# ---------------------------------------------------------------------------
# safe_filename
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\Desktop\\report.pdf", "report.pdf"),
        ("..\\..\\boot.ini.txt", "boot.ini.txt"),
        ("  .hidden.txt", "hidden.txt"),
        ("notes.txt. . ", "notes.txt"),
        ("a\x00b\r\nc.txt", "a_b_c.txt"),
        ("a<b>c|d?.txt", "a_b_c_d.txt"),
        ("<script>alert(1)</script>.txt", "script.txt"),  # the "/" counts as a folder
        ("x." + "y" * 40, "x." + "y" * 40),  # too long to be an extension
        ("a" * 5000 + ".pdf", "a" * 251 + ".pdf"),
        ("résumé 2026.pdf", "résumé 2026.pdf"),
        ("ｒｅｐｏｒｔ.pdf", "report.pdf"),  # full-width letters, NFKC-normalized
        ("CON.txt", "_CON.txt"),
        ("lpt1.pdf", "_lpt1.pdf"),
        ("", "upload"),
        (None, "upload"),
        ("....", "upload"),
        ("/", "upload"),
    ],
)
def test_safe_filename(raw: str | None, safe: str) -> None:
    assert safe_filename(raw) == safe


def test_safe_filename_shortens_long_names_but_keeps_the_extension() -> None:
    name = safe_filename("é" * 300 + ".docx")

    assert name.endswith(".docx")
    assert len(name.encode("utf-8")) <= 255


# ---------------------------------------------------------------------------
# The upload endpoint
# ---------------------------------------------------------------------------


def _manager_with_store() -> tuple[MagicMock, MagicMock]:
    store = MagicMock()
    manager = MagicMock()
    manager.specialist.vector_store = store
    return manager, store


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize("path", ["/v1/upload", "/upload"])
async def test_upload_indexes_a_valid_file(path: str) -> None:
    manager, store = _manager_with_store()

    async with _client(create_app(Settings(), manager=manager)) as client:
        response = await client.post(
            path,
            files={
                "file": ("../secret/solar.txt", b"Solar energy is growing. " * 20, "text/plain")
            },
        )

    assert response.status_code == 200
    assert response.json()["filename"] == "solar.txt"
    docs = store.add_documents.call_args.args[0]
    assert {doc.metadata["filename"] for doc in docs} == {"solar.txt"}


async def test_upload_over_the_limit_is_rejected_with_413() -> None:
    manager, store = _manager_with_store()
    app = create_app(Settings(api=APISettings(max_upload_mb=1)), manager=manager)

    async with _client(app) as client:
        just_over = await client.post(
            "/v1/upload", files={"file": ("big.txt", b"a" * (MB + 1), "text/plain")}
        )
        far_over = await client.post(
            "/v1/upload", files={"file": ("huge.txt", b"a" * (3 * MB), "text/plain")}
        )

    for response in (just_over, far_over):
        assert response.status_code == 413
        assert response.json()["error"]["code"] in {"file_too_large", "payload_too_large"}
    store.add_documents.assert_not_called()


async def test_upload_with_a_fake_extension_is_rejected() -> None:
    manager, store = _manager_with_store()

    async with _client(create_app(Settings(), manager=manager)) as client:
        response = await client.post(
            "/v1/upload",
            files={"file": ("invoice.pdf", b"MZ\x90\x00 a program", "application/pdf")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "file_signature_mismatch"
    store.add_documents.assert_not_called()


async def test_json_bodies_have_a_small_limit() -> None:
    async with _client(create_app(Settings(), manager=_manager_with_store()[0])) as client:
        response = await client.post(
            "/v1/query",
            content=b'{"question": "' + b"a" * (2 * MB) + b'"}',
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_bodies_without_a_declared_length_are_counted() -> None:
    async def chunks():  # no Content-Length: the server must count the bytes itself
        for _ in range(4):
            yield b"a" * (MB // 2)

    async with _client(create_app(Settings(), manager=_manager_with_store()[0])) as client:
        response = await client.post(
            "/v1/query", content=chunks(), headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_chunked_uploads_over_the_limit_are_stopped() -> None:
    manager, store = _manager_with_store()
    app = create_app(Settings(api=APISettings(max_upload_mb=1)), manager=manager)

    async def multipart():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.txt"\r\n\r\n'
        for _ in range(6):
            yield b"a" * (MB // 2)
        yield b"\r\n--b--\r\n"

    async with _client(app) as client:
        response = await client.post(
            "/v1/upload",
            content=multipart(),
            headers={"Content-Type": "multipart/form-data; boundary=b"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    store.add_documents.assert_not_called()


async def test_upload_parses_and_indexes_off_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    seen: dict[str, int] = {}
    manager, store = _manager_with_store()
    store.add_documents.side_effect = lambda docs: seen.setdefault("index", threading.get_ident())

    from rag_system.knowledge_base.loader import DocumentLoader

    real_loader = DocumentLoader.load_text_file

    def spy_loader(*args: object, **kwargs: object) -> object:
        seen["parse"] = threading.get_ident()
        return real_loader(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(DocumentLoader, "load_text_file", side_effect=spy_loader):
        async with _client(create_app(Settings(), manager=manager)) as client:
            response = await client.post(
                "/v1/upload", files={"file": ("a.txt", b"Wind power. " * 30, "text/plain")}
            )

    assert response.status_code == 200
    assert seen["parse"] != loop_thread
    assert seen["index"] != loop_thread


def _bus_manager(specialists: object) -> MagicMock:
    """A manager without a local specialist, like the one the API builds for the legacy bus."""
    manager = MagicMock(spec=["discover_specialists"])
    if isinstance(specialists, Exception):
        manager.discover_specialists = AsyncMock(side_effect=specialists)
    else:
        manager.discover_specialists = AsyncMock(return_value=specialists)
    return manager


_DOC_SPECIALIST = {
    "agent_id": "spec",
    "endpoint": "http://specialist.test/",
    "tools": [{"name": "document_retriever"}],
}


@respx.mock
async def test_upload_sends_chunks_to_the_document_specialist() -> None:
    ingest = respx.post("http://specialist.test/ingest").respond(200, json={"chunks_added": 1})
    manager = _bus_manager([_DOC_SPECIALIST, {"agent_id": "sql", "tools": [{"name": "sql"}]}])

    with patch("rag_system.knowledge_base.base_store.create_vector_store") as local_store:
        async with _client(create_app(Settings(), manager=manager)) as client:
            response = await client.post(
                "/v1/upload", files={"file": ("a.txt", b"Wind power. " * 30, "text/plain")}
            )

    assert response.status_code == 200
    assert ingest.call_count == 1
    sent = ingest.calls[0].request.content
    assert b'"filename": "a.txt"' in sent or b'"filename":"a.txt"' in sent
    local_store.assert_not_called()


@pytest.mark.parametrize(
    "specialists", [httpx.ConnectError("bus is down"), [_DOC_SPECIALIST]], ids=["bus", "ingest"]
)
@respx.mock
async def test_upload_writes_locally_when_the_bus_fails(specialists: object) -> None:
    respx.post("http://specialist.test/ingest").respond(500)
    store = MagicMock()

    with patch("rag_system.knowledge_base.base_store.create_vector_store", return_value=store):
        async with _client(create_app(Settings(), manager=_bus_manager(specialists))) as client:
            response = await client.post(
                "/v1/upload", files={"file": ("a.txt", b"Wind power. " * 30, "text/plain")}
            )

    assert response.status_code == 200
    store.add_documents.assert_called_once()


async def test_upload_with_no_extractable_text_is_a_422() -> None:
    manager, _ = _manager_with_store()

    async with _client(create_app(Settings(), manager=manager)) as client:
        response = await client.post(
            "/v1/upload", files={"file": ("blank.txt", b"   \n\n  ", "text/plain")}
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "no_text_extracted"
