import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from angloprojectbundle.domain.schema import ChunkRecord, DocumentRecord

IssueSeverity = Literal["fatal", "warning", "info"]

DEFAULT_MIN_CHARS = 40
DEFAULT_MAX_CHARS = 2500


@dataclass(frozen=True)
class ChunkQualityIssue:
    severity: IssueSeverity
    code: str
    message: str
    chunk_id: str | None = None
    chunk_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkQualityReport:
    document_id: str
    chunk_count: int
    fatal_count: int
    warning_count: int
    info_count: int
    min_chunk_chars: int
    max_chunk_chars: int
    average_chunk_chars: float
    content_type_counts: dict[str, int]
    issues: list[ChunkQualityIssue] = field(default_factory=list)

    @property
    def should_embed(self) -> bool:
        return self.fatal_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "chunk_count": self.chunk_count,
            "fatal_count": self.fatal_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "should_embed": self.should_embed,
            "min_chunk_chars": self.min_chunk_chars,
            "max_chunk_chars": self.max_chunk_chars,
            "average_chunk_chars": self.average_chunk_chars,
            "content_type_counts": self.content_type_counts,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def evaluate_chunk_quality(
    document: DocumentRecord,
    chunks: list[ChunkRecord],
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ChunkQualityReport:
    if min_chars < 1:
        raise ValueError("min_chars must be positive")
    if max_chars < min_chars:
        raise ValueError("max_chars must be greater than or equal to min_chars")

    issues: list[ChunkQualityIssue] = []
    issues.extend(_document_level_issues(document, chunks))
    issues.extend(_chunk_level_issues(document, chunks, min_chars, max_chars))
    issues.extend(_duplicate_issues(chunks))

    content_lengths = [len(chunk.content) for chunk in chunks]
    severity_counts = Counter(issue.severity for issue in issues)
    content_type_counts = Counter(chunk.content_type for chunk in chunks)

    return ChunkQualityReport(
        document_id=document.document_id,
        chunk_count=len(chunks),
        fatal_count=severity_counts["fatal"],
        warning_count=severity_counts["warning"],
        info_count=severity_counts["info"],
        min_chunk_chars=min(content_lengths, default=0),
        max_chunk_chars=max(content_lengths, default=0),
        average_chunk_chars=sum(content_lengths) / len(content_lengths) if content_lengths else 0.0,
        content_type_counts=dict(sorted(content_type_counts.items())),
        issues=issues,
    )


def write_quality_report(report: ChunkQualityReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def _document_level_issues(document: DocumentRecord, chunks: list[ChunkRecord]) -> list[ChunkQualityIssue]:
    if document.markdown_chars > 0 and not chunks:
        return [
            ChunkQualityIssue(
                severity="fatal",
                code="no_chunks_for_non_empty_document",
                message="Document has extracted Markdown but produced no chunks.",
            )
        ]
    return []


def _chunk_level_issues(
    document: DocumentRecord,
    chunks: list[ChunkRecord],
    min_chars: int,
    max_chars: int,
) -> list[ChunkQualityIssue]:
    issues: list[ChunkQualityIssue] = []

    for chunk in chunks:
        issues.extend(_required_field_issues(chunk))

        content_length = len(chunk.content.strip())
        if content_length < min_chars:
            issues.append(_warning(chunk, "very_short_chunk", f"Chunk is very short: {content_length} characters."))
        if content_length > max_chars:
            issues.append(_warning(chunk, "very_large_chunk", f"Chunk is very large: {content_length} characters."))
        if chunk.section_heading is None:
            issues.append(_warning(chunk, "missing_section_heading", "Chunk has no section heading."))
        if chunk.content_type == "table" and "<table" not in chunk.content.lower():
            issues.append(_warning(chunk, "table_chunk_without_table_markup", "Table chunk does not contain table markup."))
        if chunk.document_id != document.document_id:
            issues.append(_fatal(chunk, "wrong_document_id", "Chunk document_id does not match the document."))

    return issues


def _required_field_issues(chunk: ChunkRecord) -> list[ChunkQualityIssue]:
    issues: list[ChunkQualityIssue] = []
    if not chunk.document_id:
        issues.append(_fatal(chunk, "missing_document_id", "Chunk is missing document_id."))
    if not chunk.source_url:
        issues.append(_fatal(chunk, "missing_source_url", "Chunk is missing source_url."))
    if not chunk.content_hash:
        issues.append(_fatal(chunk, "missing_content_hash", "Chunk is missing content_hash."))
    return issues


def _duplicate_issues(chunks: list[ChunkRecord]) -> list[ChunkQualityIssue]:
    issues: list[ChunkQualityIssue] = []
    chunk_id_counts = Counter(chunk.chunk_id for chunk in chunks)
    content_hash_counts = Counter((chunk.document_id, chunk.content_hash) for chunk in chunks)

    for chunk in chunks:
        if chunk_id_counts[chunk.chunk_id] > 1:
            issues.append(_fatal(chunk, "duplicate_chunk_id", "Duplicate chunk_id found."))
        if content_hash_counts[(chunk.document_id, chunk.content_hash)] > 1:
            issues.append(_warning(chunk, "duplicate_content_hash", "Duplicate content hash found in the same document."))

    return issues


def _fatal(chunk: ChunkRecord, code: str, message: str) -> ChunkQualityIssue:
    return ChunkQualityIssue(
        severity="fatal",
        code=code,
        message=message,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
    )


def _warning(chunk: ChunkRecord, code: str, message: str) -> ChunkQualityIssue:
    return ChunkQualityIssue(
        severity="warning",
        code=code,
        message=message,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
    )
