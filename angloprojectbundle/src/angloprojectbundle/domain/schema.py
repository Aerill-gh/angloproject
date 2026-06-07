from dataclasses import asdict, dataclass, field
import hashlib
from typing import Any, Literal


ChunkContentType = Literal["text", "table", "figure_summary", "image_summary", "mixed"]


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    blob_name: str
    source_url: str
    etag: str | None
    analyzer_id: str
    json_path: str
    markdown_path: str
    markdown_chars: int
    has_tables: bool
    has_figures: bool
    has_images: bool
    page_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty("document_id", self.document_id)
        _require_non_empty("blob_name", self.blob_name)
        _require_non_empty("source_url", self.source_url)
        _require_non_empty("analyzer_id", self.analyzer_id)
        _require_non_empty("json_path", self.json_path)
        _require_non_empty("markdown_path", self.markdown_path)
        _require_non_negative("markdown_chars", self.markdown_chars)
        _require_non_negative("page_count", self.page_count)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DocumentRecord":
        return cls(
            document_id=str(payload["document_id"]),
            blob_name=str(payload["blob_name"]),
            source_url=str(payload["source_url"]),
            etag=payload.get("etag"),
            analyzer_id=str(payload["analyzer_id"]),
            json_path=str(payload["json_path"]),
            markdown_path=str(payload["markdown_path"]),
            markdown_chars=int(payload.get("markdown_chars", 0)),
            has_tables=bool(payload.get("has_tables", False)),
            has_figures=bool(payload.get("has_figures", False)),
            has_images=bool(payload.get("has_images", False)),
            page_count=int(payload.get("page_count", 0)),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    content_type: ChunkContentType
    source_url: str
    content_hash: str
    section_heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty("chunk_id", self.chunk_id)
        _require_non_empty("document_id", self.document_id)
        _require_non_negative("chunk_index", self.chunk_index)
        _require_non_empty("content", self.content)
        _require_non_empty("source_url", self.source_url)
        _require_non_empty("content_hash", self.content_hash)
        _validate_content_type(self.content_type)

        if self.page_start is not None:
            _require_positive("page_start", self.page_start)
        if self.page_end is not None:
            _require_positive("page_end", self.page_end)
        if self.page_start is not None and self.page_end is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")

    @classmethod
    def create(
        cls,
        document_id: str,
        chunk_index: int,
        content: str,
        content_type: ChunkContentType,
        source_url: str,
        section_heading: str | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ChunkRecord":
        content_hash = hash_text(content)
        return cls(
            chunk_id=chunk_id_for(document_id, chunk_index, content_hash),
            document_id=document_id,
            chunk_index=chunk_index,
            content=content,
            content_type=content_type,
            source_url=source_url,
            content_hash=content_hash,
            section_heading=section_heading,
            page_start=page_start,
            page_end=page_end,
            metadata=metadata or {},
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChunkRecord":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            chunk_index=int(payload["chunk_index"]),
            content=str(payload["content"]),
            content_type=payload["content_type"],
            source_url=str(payload["source_url"]),
            content_hash=str(payload["content_hash"]),
            section_heading=payload.get("section_heading"),
            page_start=payload.get("page_start"),
            page_end=payload.get("page_end"),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbeddedChunkRecord:
    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    content_type: ChunkContentType
    source_url: str
    content_hash: str
    embedding: list[float]
    embedding_model: str
    embedding_dimensions: int
    embedded_at: str
    section_heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty("chunk_id", self.chunk_id)
        _require_non_empty("document_id", self.document_id)
        _require_non_negative("chunk_index", self.chunk_index)
        _require_non_empty("content", self.content)
        _require_non_empty("source_url", self.source_url)
        _require_non_empty("content_hash", self.content_hash)
        _validate_content_type(self.content_type)
        _require_non_empty("embedding_model", self.embedding_model)
        _require_non_empty("embedded_at", self.embedded_at)
        _require_positive("embedding_dimensions", self.embedding_dimensions)
        if len(self.embedding) != self.embedding_dimensions:
            raise ValueError("embedding length must match embedding_dimensions")
        if self.page_start is not None:
            _require_positive("page_start", self.page_start)
        if self.page_end is not None:
            _require_positive("page_end", self.page_end)
        if self.page_start is not None and self.page_end is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")

    @classmethod
    def from_chunk(
        cls,
        chunk: ChunkRecord,
        embedding: list[float],
        embedding_model: str,
        embedded_at: str,
    ) -> "EmbeddedChunkRecord":
        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            content_type=chunk.content_type,
            source_url=chunk.source_url,
            content_hash=chunk.content_hash,
            embedding=embedding,
            embedding_model=embedding_model,
            embedding_dimensions=len(embedding),
            embedded_at=embedded_at,
            section_heading=chunk.section_heading,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            metadata=chunk.metadata,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EmbeddedChunkRecord":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            chunk_index=int(payload["chunk_index"]),
            content=str(payload["content"]),
            content_type=payload["content_type"],
            source_url=str(payload["source_url"]),
            content_hash=str(payload["content_hash"]),
            embedding=[float(value) for value in payload["embedding"]],
            embedding_model=str(payload["embedding_model"]),
            embedding_dimensions=int(payload["embedding_dimensions"]),
            embedded_at=str(payload["embedded_at"]),
            section_heading=payload.get("section_heading"),
            page_start=payload.get("page_start"),
            page_end=payload.get("page_end"),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievedContext:
    citation_label: str
    chunk_id: str
    document_id: str
    content: str
    score: float
    content_type: str | None = None
    source_url: str | None = None
    section_heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty("citation_label", self.citation_label)
        _require_non_empty("chunk_id", self.chunk_id)
        _require_non_empty("document_id", self.document_id)
        _require_non_empty("content", self.content)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    contexts: list[RetrievedContext]

    @property
    def has_contexts(self) -> bool:
        return bool(self.contexts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "has_contexts": self.has_contexts,
            "contexts": [context.to_dict() for context in self.contexts],
        }


@dataclass(frozen=True)
class MemoryRecord:
    session_id: str
    user_id: str
    turn_id: str
    user_message: str
    assistant_message: str
    created_at: str
    memory_type: str = "conversation_turn"
    importance: float = 0.5
    summary: str | None = None
    embedding: list[float] | None = None
    expires_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty("session_id", self.session_id)
        _require_non_empty("user_id", self.user_id)
        _require_non_empty("turn_id", self.turn_id)
        _require_non_empty("user_message", self.user_message)
        _require_non_empty("assistant_message", self.assistant_message)
        _require_non_empty("created_at", self.created_at)
        _require_non_empty("memory_type", self.memory_type)
        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerResult:
    question: str
    answer: str
    citations: list[str]
    model: str
    contexts_used: list[RetrievedContext]
    memory_used: list[MemoryRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_non_empty("question", self.question)
        _require_non_empty("answer", self.answer)
        _require_non_empty("model", self.model)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "model": self.model,
            "contexts_used": [context.to_dict() for context in self.contexts_used],
            "memory_used": [memory.to_dict() for memory in self.memory_used],
        }


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_id_for(document_id: str, chunk_index: int, content_hash: str) -> str:
    _require_non_empty("document_id", document_id)
    _require_non_negative("chunk_index", chunk_index)
    _require_non_empty("content_hash", content_hash)
    return f"{document_id}:chunk-{chunk_index:05d}:{content_hash[:12]}"


def _validate_content_type(content_type: str) -> None:
    valid_content_types = {"text", "table", "figure_summary", "image_summary", "mixed"}
    if content_type not in valid_content_types:
        raise ValueError(f"Unsupported chunk content_type: {content_type}")


def _require_non_empty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"{name} is required")


def _require_non_negative(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be positive")
