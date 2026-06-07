import json

from angloprojectbundle.domain.schema import ChunkRecord, DocumentRecord
from angloprojectbundle.pipelines.chunk_quality import evaluate_chunk_quality, write_quality_report


def test_quality_report_blocks_embedding_when_non_empty_document_has_no_chunks():
    report = evaluate_chunk_quality(document=make_document(markdown_chars=100), chunks=[])

    assert not report.should_embed
    assert report.fatal_count == 1
    assert report.issues[0].code == "no_chunks_for_non_empty_document"


def test_quality_report_allows_empty_document_with_no_chunks():
    report = evaluate_chunk_quality(document=make_document(markdown_chars=0), chunks=[])

    assert report.should_embed
    assert report.fatal_count == 0
    assert report.chunk_count == 0


def test_quality_report_warns_about_short_large_heading_and_bad_table_chunks():
    chunks = [
        make_chunk(content="tiny", section_heading=None),
        make_chunk(
            chunk_index=1,
            content="x" * 60,
            content_type="table",
            section_heading="Tables",
        ),
    ]

    report = evaluate_chunk_quality(document=make_document(), chunks=chunks, min_chars=10, max_chars=50)
    codes = {issue.code for issue in report.issues}

    assert report.should_embed
    assert report.warning_count == 4
    assert "very_short_chunk" in codes
    assert "very_large_chunk" in codes
    assert "missing_section_heading" in codes
    assert "table_chunk_without_table_markup" in codes


def test_quality_report_detects_duplicate_chunk_ids_and_content_hashes():
    chunk = make_chunk(content="same content")
    duplicate = ChunkRecord.from_dict(chunk.to_dict())

    report = evaluate_chunk_quality(document=make_document(), chunks=[chunk, duplicate])
    codes = [issue.code for issue in report.issues]

    assert not report.should_embed
    assert codes.count("duplicate_chunk_id") == 2
    assert codes.count("duplicate_content_hash") == 2


def test_quality_report_detects_wrong_document_id():
    chunk = make_chunk(document_id="other-doc", content="valid length content")

    report = evaluate_chunk_quality(document=make_document(), chunks=[chunk], min_chars=5)

    assert not report.should_embed
    assert any(issue.code == "wrong_document_id" for issue in report.issues)


def test_quality_report_contains_summary_stats():
    chunks = [
        make_chunk(content="First chunk content.", content_type="text"),
        make_chunk(chunk_index=1, content="<table><tr><td>Total</td></tr></table>", content_type="table"),
    ]

    report = evaluate_chunk_quality(document=make_document(), chunks=chunks, min_chars=5)

    assert report.chunk_count == 2
    assert report.min_chunk_chars == len("First chunk content.")
    assert report.max_chunk_chars == len("<table><tr><td>Total</td></tr></table>")
    assert report.content_type_counts == {"table": 1, "text": 1}


def test_write_quality_report_writes_json(tmp_path):
    report = evaluate_chunk_quality(document=make_document(), chunks=[make_chunk(content="First chunk content.")])
    output_path = tmp_path / "chunk_quality" / "doc-1.json"

    write_quality_report(report, output_path)

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["document_id"] == "doc-1"
    assert payload["should_embed"] is True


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
        has_tables=True,
        has_figures=False,
        has_images=False,
        page_count=2,
    )


def make_chunk(
    document_id: str = "doc-1",
    chunk_index: int = 0,
    content: str = "This is a valid chunk.",
    content_type: str = "text",
    section_heading: str | None = "Overview",
) -> ChunkRecord:
    return ChunkRecord.create(
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        content_type=content_type,
        source_url="https://example.test/reports/report.pdf",
        section_heading=section_heading,
    )
