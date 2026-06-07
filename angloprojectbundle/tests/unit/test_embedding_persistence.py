import pytest

from angloprojectbundle.domain.schema import ChunkRecord, DocumentRecord, EmbeddedChunkRecord
from angloprojectbundle.pipelines.chunk_quality import evaluate_chunk_quality
from angloprojectbundle.pipelines.embedding_persistence import (
    EmbeddingPersistenceError,
    embed_chunks,
    read_embedded_chunks_jsonl,
    write_embedded_chunks_jsonl,
)


def test_embed_chunks_persists_jsonl_records(tmp_path):
    chunks = [make_chunk(0, "First chunk."), make_chunk(1, "Second chunk.")]
    output_path = tmp_path / "embeddings" / "doc-1.jsonl"

    records = embed_chunks(
        chunks=chunks,
        embedding_client=FakeEmbeddingClient(),
        embedding_model="text-embedding-3-large",
        output_path=output_path,
    )
    restored = read_embedded_chunks_jsonl(output_path)

    assert restored == records
    assert records[0].embedding == [12.0, 0.0]
    assert records[0].embedding_model == "text-embedding-3-large"
    assert records[0].embedding_dimensions == 2


def test_embed_chunks_skips_unchanged_existing_records(tmp_path):
    chunks = [make_chunk(0, "First chunk."), make_chunk(1, "Second chunk.")]
    output_path = tmp_path / "embeddings" / "doc-1.jsonl"
    client = FakeEmbeddingClient()

    first_records = embed_chunks(chunks, client, "text-embedding-3-large", output_path)
    second_records = embed_chunks(chunks, client, "text-embedding-3-large", output_path)

    assert second_records == first_records
    assert client.calls == 1


def test_embed_chunks_reembeds_changed_chunk(tmp_path):
    initial_chunks = [make_chunk(0, "First chunk.")]
    changed_chunks = [make_chunk(0, "First chunk changed.")]
    output_path = tmp_path / "embeddings" / "doc-1.jsonl"
    client = FakeEmbeddingClient()

    first_records = embed_chunks(initial_chunks, client, "text-embedding-3-large", output_path)
    second_records = embed_chunks(changed_chunks, client, "text-embedding-3-large", output_path)

    assert client.calls == 2
    assert first_records[0].content_hash != second_records[0].content_hash
    assert second_records[0].content == "First chunk changed."


def test_embed_chunks_reembeds_when_model_changes(tmp_path):
    chunks = [make_chunk(0, "First chunk.")]
    output_path = tmp_path / "embeddings" / "doc-1.jsonl"
    client = FakeEmbeddingClient()

    embed_chunks(chunks, client, "model-a", output_path)
    records = embed_chunks(chunks, client, "model-b", output_path)

    assert client.calls == 2
    assert records[0].embedding_model == "model-b"


def test_embed_chunks_blocks_when_quality_report_has_fatal_issues(tmp_path):
    document = make_document(markdown_chars=100)
    quality_report = evaluate_chunk_quality(document=document, chunks=[])

    with pytest.raises(EmbeddingPersistenceError, match="fatal issues"):
        embed_chunks([], FakeEmbeddingClient(), "text-embedding-3-large", tmp_path / "doc-1.jsonl", quality_report)


def test_embedded_chunk_record_validates_embedding_dimensions():
    chunk = make_chunk(0, "First chunk.")

    with pytest.raises(ValueError, match="embedding length"):
        EmbeddedChunkRecord(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            content_type=chunk.content_type,
            source_url=chunk.source_url,
            content_hash=chunk.content_hash,
            embedding=[1.0],
            embedding_model="text-embedding-3-large",
            embedding_dimensions=2,
            embedded_at="2026-06-07T00:00:00+00:00",
        )


def test_write_and_read_empty_embedded_chunks_jsonl(tmp_path):
    output_path = tmp_path / "embeddings" / "doc-1.jsonl"

    write_embedded_chunks_jsonl([], output_path)

    assert read_embedded_chunks_jsonl(output_path) == []


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(text)), float(index)] for index, text in enumerate(texts)]


def make_document(markdown_chars: int = 100) -> DocumentRecord:
    return DocumentRecord(
        document_id="doc-1",
        blob_name="reports/report.pdf",
        source_url="https://example.test/reports/report.pdf",
        etag="etag-1",
        analyzer_id="prebuilt-documentSearch",
        json_path="outputs/doc-1.json",
        markdown_path="outputs/doc-1.md",
        markdown_chars=markdown_chars,
        has_tables=False,
        has_figures=False,
        has_images=False,
        page_count=1,
    )


def make_chunk(chunk_index: int, content: str) -> ChunkRecord:
    return ChunkRecord.create(
        document_id="doc-1",
        chunk_index=chunk_index,
        content=content,
        content_type="text",
        source_url="https://example.test/reports/report.pdf",
        section_heading="Overview",
    )
