"""Shared, dependency-free text chunking for retrieval and document-training preparation."""
from __future__ import annotations


def split_text_chunks(
    text: str, *, chunk_chars: int = 1400, overlap_chars: int = 180
) -> list[str]:
    """Normalize text and split it at line boundaries where practical."""
    if chunk_chars < 256 or overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("invalid chunk sizes")
    normalized = "\n".join(
        line.rstrip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_chars)
        if end < len(normalized):
            boundary = normalized.rfind("\n", start + chunk_chars // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks
