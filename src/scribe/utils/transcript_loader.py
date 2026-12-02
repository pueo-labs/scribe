"""
Transcript loading helpers for text-based downstream commands.
"""

from __future__ import annotations

import codecs
import zipfile
from io import BytesIO
from pathlib import Path

SUPPORTED_TRANSCRIPT_EXTENSIONS = {".txt", ".md", ".docx"}
MAX_TRANSCRIPT_BYTES = 50 * 1024 * 1024
MAX_DOCX_EXPANDED_BYTES = 100 * 1024 * 1024
MAX_DOCX_ENTRY_BYTES = 25 * 1024 * 1024
MAX_DOCX_ENTRIES = 2_048
MAX_DOCX_COMPRESSION_RATIO = 100
MAX_TRANSCRIPT_CHARS = 50_000_000


def is_supported_transcript_file(path: Path) -> bool:
    """Return True if transcript extension is supported."""
    return path.suffix.lower() in SUPPORTED_TRANSCRIPT_EXTENSIONS


def read_transcript_bytes(path: Path) -> bytes:
    """Read a bounded snapshot for parsing and source identification."""
    if path.stat().st_size > MAX_TRANSCRIPT_BYTES:
        raise ValueError("Transcript exceeds the 50 MB input limit")
    with path.open("rb") as stream:
        data = stream.read(MAX_TRANSCRIPT_BYTES + 1)
    if len(data) > MAX_TRANSCRIPT_BYTES:
        raise ValueError("Transcript exceeds the 50 MB input limit")
    return data


def _decode_text(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    if len(text) > MAX_TRANSCRIPT_CHARS:
        raise ValueError("Decoded transcript exceeds the character limit")
    return text


def _validate_docx_archive(package: BytesIO) -> None:
    """Check the same ZIP package that the document parser will read."""
    try:
        with zipfile.ZipFile(package) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_DOCX_ENTRIES:
                raise ValueError("DOCX transcript contains too many archive entries")
            expanded_total = 0
            for entry in entries:
                if entry.flag_bits & 0x1:
                    raise ValueError("Encrypted DOCX transcripts are not supported")
                if entry.file_size > MAX_DOCX_ENTRY_BYTES:
                    raise ValueError("DOCX transcript contains an oversized entry")
                expanded_total += entry.file_size
                if expanded_total > MAX_DOCX_EXPANDED_BYTES:
                    raise ValueError("DOCX transcript expands beyond the safety limit")
                if entry.file_size and (
                    entry.compress_size == 0
                    or entry.file_size / entry.compress_size > MAX_DOCX_COMPRESSION_RATIO
                ):
                    raise ValueError("DOCX transcript has a suspicious compression ratio")
    except zipfile.BadZipFile as error:
        raise ValueError("DOCX transcript is not a valid ZIP package") from error


def _read_docx(path: Path, data: bytes) -> str:
    # Imported lazily so .txt/.md loading never depends on python-docx being present.
    from docx import Document

    package = BytesIO(data)
    _validate_docx_archive(package)
    package.seek(0)
    try:
        doc = Document(package)
    except Exception as e:
        raise ValueError(f"Failed to read DOCX transcript: {e}") from e

    paragraphs: list[str] = []
    character_count = 0
    for paragraph in doc.paragraphs:
        character_count += len(paragraph.text) + 1
        if character_count > MAX_TRANSCRIPT_CHARS:
            raise ValueError("DOCX transcript exceeds the character limit")
        paragraphs.append(paragraph.text)
    return "\n".join(paragraphs)


def load_transcript_text(path: Path, *, data: bytes | None = None) -> str:
    """Load transcript text from .txt, .md, or .docx."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TRANSCRIPT_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_TRANSCRIPT_EXTENSIONS))
        raise ValueError(f"Unsupported transcript format: {suffix}. Supported: {supported}")
    if data is None:
        data = read_transcript_bytes(path)
    if suffix == ".docx":
        return _read_docx(path, data)
    return _decode_text(data)
