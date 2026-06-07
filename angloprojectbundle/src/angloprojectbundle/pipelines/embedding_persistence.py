import json
from datetime import datetime, timezone
from pathlib import Path

from angloprojectbundle.domain.schema import ChunkRecord, EmbeddedChunkRecord
from angloprojectbundle.integrations.embeddings import EmbeddingClient, validate_embedding_response
from angloprojectbundle.pipelines.chunk_quality import ChunkQualityReport


class EmbeddingPersistenceError(RuntimeError):
    """Raised when chunks should not be embedded or persisted."""


def embed_chunks(
    chunks: list[ChunkRecord],
    embedding_client: EmbeddingClient,
    embedding_model: str,
    output_path: Path,
    quality_report: ChunkQualityReport | None = None,
) -> list[EmbeddedChunkRecord]:
    if quality_report is not None and not quality_report.should_embed:
        raise EmbeddingPersistenceError("Chunk quality report has fatal issues; embedding is blocked.")

    existing_records = load_embedded_chunks_by_id(output_path)
    records_to_keep: list[EmbeddedChunkRecord] = []
    chunks_to_embed: list[ChunkRecord] = []

    for chunk in chunks:
        existing_record = existing_records.get(chunk.chunk_id)
        if is_unchanged_embedding(chunk, existing_record, embedding_model):
            records_to_keep.append(existing_record)
        else:
            chunks_to_embed.append(chunk)

    new_records: list[EmbeddedChunkRecord] = []
    if chunks_to_embed:
        embeddings = embedding_client.embed_texts([chunk.content for chunk in chunks_to_embed])
        validate_embedding_response(texts=[chunk.content for chunk in chunks_to_embed], embeddings=embeddings)
        embedded_at = utc_now()
        new_records = [
            EmbeddedChunkRecord.from_chunk(
                chunk=chunk,
                embedding=embedding,
                embedding_model=embedding_model,
                embedded_at=embedded_at,
            )
            for chunk, embedding in zip(chunks_to_embed, embeddings, strict=True)
        ]

    records = sorted(records_to_keep + new_records, key=lambda record: record.chunk_index)
    write_embedded_chunks_jsonl(records, output_path)
    return records


def is_unchanged_embedding(
    chunk: ChunkRecord,
    existing_record: EmbeddedChunkRecord | None,
    embedding_model: str,
) -> bool:
    return (
        existing_record is not None
        and existing_record.chunk_id == chunk.chunk_id
        and existing_record.content_hash == chunk.content_hash
        and existing_record.embedding_model == embedding_model
    )


def write_embedded_chunks_jsonl(records: list[EmbeddedChunkRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def read_embedded_chunks_jsonl(input_path: Path) -> list[EmbeddedChunkRecord]:
    if not input_path.exists():
        return []

    records: list[EmbeddedChunkRecord] = []
    with input_path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(EmbeddedChunkRecord.from_dict(json.loads(line)))
    return records


def load_embedded_chunks_by_id(input_path: Path) -> dict[str, EmbeddedChunkRecord]:
    return {record.chunk_id: record for record in read_embedded_chunks_jsonl(input_path)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
