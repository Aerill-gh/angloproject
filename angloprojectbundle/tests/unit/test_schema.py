import pytest

from angloprojectbundle.domain.schema import ChunkRecord, DocumentRecord, chunk_id_for, hash_text


def test_document_record_round_trips_to_dict():
    record = DocumentRecord(
        document_id="doc-1",
        blob_name="reports/report.pdf",
        source_url="https://example.test/reports/report.pdf",
        etag="etag-1",
        analyzer_id="prebuilt-documentSearch",
        json_path="outputs/doc-1.json",
        markdown_path="outputs/doc-1.md",
        markdown_chars=1000,
        has_tables=True,
        has_figures=False,
        has_images=True,
        page_count=4,
        metadata={"department": "finance"},
    )

    restored = DocumentRecord.from_dict(record.to_dict())

    assert restored == record


def test_document_record_validates_required_fields():
    with pytest.raises(ValueError, match="document_id"):
        DocumentRecord(
            document_id="",
            blob_name="reports/report.pdf",
            source_url="https://example.test/reports/report.pdf",
            etag=None,
            analyzer_id="prebuilt-documentSearch",
            json_path="outputs/doc-1.json",
            markdown_path="outputs/doc-1.md",
            markdown_chars=1000,
            has_tables=False,
            has_figures=False,
            has_images=False,
            page_count=1,
        )


def test_chunk_record_create_generates_deterministic_id_and_hash():
    chunk = ChunkRecord.create(
        document_id="doc-1",
        chunk_index=3,
        content="Revenue increased in Q1.",
        content_type="text",
        source_url="https://example.test/reports/report.pdf",
        section_heading="Financial Highlights",
        page_start=2,
        page_end=2,
        metadata={"source": "markdown"},
    )
    expected_hash = hash_text("Revenue increased in Q1.")

    assert chunk.content_hash == expected_hash
    assert chunk.chunk_id == chunk_id_for("doc-1", 3, expected_hash)
    assert chunk.chunk_id == "doc-1:chunk-00003:d992e585a232"


def test_chunk_record_round_trips_to_dict():
    chunk = ChunkRecord.create(
        document_id="doc-1",
        chunk_index=0,
        content="| metric | value |",
        content_type="table",
        source_url="https://example.test/reports/report.pdf",
        page_start=1,
        page_end=1,
    )

    restored = ChunkRecord.from_dict(chunk.to_dict())

    assert restored == chunk


def test_chunk_record_validates_page_range():
    with pytest.raises(ValueError, match="page_end"):
        ChunkRecord.create(
            document_id="doc-1",
            chunk_index=0,
            content="Revenue increased.",
            content_type="text",
            source_url="https://example.test/reports/report.pdf",
            page_start=3,
            page_end=2,
        )


def test_chunk_record_rejects_unsupported_content_type():
    with pytest.raises(ValueError, match="content_type"):
        ChunkRecord.create(
            document_id="doc-1",
            chunk_index=0,
            content="Revenue increased.",
            content_type="audio",
            source_url="https://example.test/reports/report.pdf",
        )
