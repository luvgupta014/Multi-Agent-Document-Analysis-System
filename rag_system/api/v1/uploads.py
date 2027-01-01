"""Checks every uploaded file must pass before anything parses it.

``validate_upload(filename, data, max_bytes=...)`` returns a ``ValidatedUpload`` or raises
``UploadRejected``, an ``APIError`` that the API turns into the standard error response.
It has no FastAPI dependency, so the ingestion pipeline (Task 6) and the documents API
(Task 7) can call it too.

The checks, in order:

1. **Extension**: only ``.txt``, ``.pdf`` and ``.docx``, read from the cleaned filename.
2. **Size**: at most ``max_bytes``, and not empty.
3. **File signature**: the first bytes must match the extension, so a program renamed to
   ``invoice.pdf`` is refused. PDFs start with ``%PDF-``. DOCX files are ZIP archives that
   contain ``word/document.xml``. Text must be UTF-8 without NUL bytes.
4. **Unpacked size** (DOCX): a small ZIP can expand to gigabytes (a "zip bomb"), so the
   sizes the archive declares must add up to at most ``max_unpacked_bytes``.

``safe_filename`` cleans the name the client sent: no folders, no control characters,
no leading dots, no Windows device names, at most 255 bytes.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field

from fastapi import UploadFile

from rag_system.api.v1.errors import APIError

ALLOWED_EXTENSIONS: tuple[str, ...] = (".txt", ".pdf", ".docx")
MAX_UNPACKED_BYTES = 100 * 1024 * 1024
"""Largest total a DOCX archive may unpack to. Word files of 10 MB rarely reach 50 MB."""

_MAX_ARCHIVE_MEMBERS = 10_000
_PDF_HEADER_WINDOW = 1024  # the PDF spec lets readers find %PDF- within the first 1024 bytes
_DOCX_REQUIRED = ("[Content_Types].xml", "word/document.xml")
_MAX_NAME_BYTES = 255
_MAX_EXTENSION_CHARS = 16
_KEEP = frozenset("._- ()")
_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{n}" for n in range(1, 10)}
    | {f"LPT{n}" for n in range(1, 10)}
)


class UploadRejected(APIError):
    """The upload failed a check. ``status_code`` is 413 for size, otherwise 422."""


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str
    """The cleaned filename, safe to show and to use as a file name."""

    extension: str
    """Lowercase, with the dot: ``.txt``, ``.pdf`` or ``.docx``."""

    size: int
    """Bytes."""

    data: bytes = field(repr=False)

    @property
    def file_type(self) -> str:
        """``txt``, ``pdf`` or ``docx``."""
        return self.extension.lstrip(".")


def safe_filename(name: str | None, default: str = "upload") -> str:
    """A cleaned version of a client-supplied filename, or ``default`` if nothing is left."""
    text = unicodedata.normalize("NFKC", name or "")
    text = re.split(r"[\\/]", text)[-1]  # drop folders, written either way
    text = "".join(ch if ch.isalnum() or ch in _KEEP else "_" for ch in text)
    text = re.sub(r"_+", "_", text).strip(" ._")

    stem, dot, extension = text.rpartition(".")
    suffix = f".{extension}" if dot else ""
    if not dot or len(suffix) > _MAX_EXTENSION_CHARS:  # no extension, or not a real one
        stem, suffix = text, ""
    stem = stem.strip(" ._")
    if not stem:
        return default
    if stem.split(".")[0].upper() in _WINDOWS_DEVICES:
        stem = f"_{stem}"

    stem = stem[:_MAX_NAME_BYTES]  # a character is at least one byte
    while len((stem + suffix).encode("utf-8")) > _MAX_NAME_BYTES:
        stem = stem[:-1]
    return stem + suffix


def validate_upload(
    filename: str | None,
    data: bytes,
    *,
    max_bytes: int,
    max_unpacked_bytes: int = MAX_UNPACKED_BYTES,
) -> ValidatedUpload:
    """Check an upload; raise ``UploadRejected`` with a short reason if it fails."""
    name = safe_filename(filename)
    extension = name.rpartition(".")[2].lower() if "." in name else ""
    extension = f".{extension}" if extension else ""

    if extension not in ALLOWED_EXTENSIONS:
        raise UploadRejected(
            422,
            "unsupported_file_type",
            f"{name}: only {', '.join(ALLOWED_EXTENSIONS)} files can be uploaded.",
        )
    if len(data) > max_bytes:
        raise UploadRejected(
            413,
            "file_too_large",
            f"{name} is larger than the {_format_bytes(max_bytes)} limit.",
        )
    if not data:
        raise UploadRejected(422, "empty_file", f"{name} is empty.")

    if extension == ".pdf":
        _check_pdf(name, data)
    elif extension == ".docx":
        _check_docx(name, data, max_unpacked_bytes)
    else:
        _check_text(name, data)
    return ValidatedUpload(filename=name, extension=extension, size=len(data), data=data)


async def read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read at most ``max_bytes + 1`` bytes, enough for ``validate_upload`` to see oversize."""
    return await file.read(max_bytes + 1)


def _mismatch(name: str, expected: str) -> UploadRejected:
    return UploadRejected(
        422,
        "file_signature_mismatch",
        f"{name}: the content is not a {expected} file, whatever its extension says.",
    )


def _check_pdf(name: str, data: bytes) -> None:
    if b"%PDF-" not in data[:_PDF_HEADER_WINDOW]:
        raise _mismatch(name, "PDF")


def _check_docx(name: str, data: bytes, max_unpacked_bytes: int) -> None:
    if not data.startswith(b"PK\x03\x04"):
        raise _mismatch(name, "Word (.docx)")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
    except zipfile.BadZipFile:
        raise _mismatch(name, "Word (.docx)") from None

    unpacked = sum(member.file_size for member in members)
    if len(members) > _MAX_ARCHIVE_MEMBERS or unpacked > max_unpacked_bytes:
        raise UploadRejected(
            422,
            "file_too_complex",
            f"{name} would unpack to more than {_format_bytes(max_unpacked_bytes)}.",
        )
    names = {member.filename for member in members}
    if not all(required in names for required in _DOCX_REQUIRED):
        raise _mismatch(name, "Word (.docx)")


def _check_text(name: str, data: bytes) -> None:
    if b"\x00" in data:
        raise UploadRejected(
            422, "invalid_text_file", f"{name} looks like a binary file, not text."
        )
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        raise UploadRejected(
            422, "invalid_text_file", f"{name} is not UTF-8 text. Save it as UTF-8 and retry."
        ) from None


def _format_bytes(size: int) -> str:
    mib = size / (1024 * 1024)
    return f"{mib:g} MiB" if mib >= 1 else f"{size:,} bytes"
