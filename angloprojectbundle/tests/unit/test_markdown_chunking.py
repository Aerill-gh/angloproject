from pathlib import Path

import pytest

from angloprojectbundle.domain.schema import DocumentRecord
from angloprojectbundle.pipelines.markdown_chunking import (
    chunk_markdown_document,
    read_chunks_jsonl,
    split_markdown_sections,
    split_tables,
    write_chunks_jsonl,
)


def test_chunk_markdown_document_preserves_headings():
    chunks = chunk_markdown_document(
        document=make_document(),
        markdown="# Overview\n\nIntro text.\n\n## Financials\n\nRevenue increased.",
    )

    assert [chunk.section_heading for chunk in chunks] == ["Overview", "Financials"]
    assert chunks[0].content.startswith("# Overview")
    assert chunks[1].content.startswith("## Financials")
    assert chunks[0].metadata["blob_name"] == "reports/report.pdf"


def test_chunk_markdown_document_preserves_html_tables_as_table_chunks():
    markdown = "# Metrics\n\nBefore table.\n\n<table><tr><td>Total</td></tr></table>\n\nAfter table."

    chunks = chunk_markdown_document(document=make_document(), markdown=markdown)

    assert [chunk.content_type for chunk in chunks] == ["text", "table", "text"]
    assert chunks[1].content == "<table><tr><td>Total</td></tr></table>"
    assert chunks[1].section_heading == "Metrics"


def test_chunk_markdown_document_splits_long_sections():
    markdown = "# Long\n\n" + " ".join(f"word{i}" for i in range(80))

    chunks = chunk_markdown_document(document=make_document(), markdown=markdown, max_chars=120)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 120 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunk_markdown_document_returns_empty_list_for_empty_markdown():
    assert chunk_markdown_document(document=make_document(), markdown=" \n\n ") == []


def test_chunk_markdown_document_is_deterministic():
    document = make_document()
    markdown = "# Overview\n\nIntro text."

    first = chunk_markdown_document(document=document, markdown=markdown)
    second = chunk_markdown_document(document=document, markdown=markdown)

    assert [chunk.to_dict() for chunk in first] == [chunk.to_dict() for chunk in second]


def test_write_and_read_chunks_jsonl_round_trip(tmp_path):
    chunks = chunk_markdown_document(document=make_document(), markdown="# Overview\n\nIntro text.")
    output_path = tmp_path / "chunks" / "doc-1.jsonl"

    write_chunks_jsonl(chunks, output_path)
    restored = read_chunks_jsonl(output_path)

    assert restored == chunks


def test_chunk_markdown_document_validates_max_chars():
    with pytest.raises(ValueError, match="max_chars"):
        chunk_markdown_document(document=make_document(), markdown="text", max_chars=0)


def test_split_helpers_are_stable():
    sections = split_markdown_sections("Preamble\n\n# Heading\n\nBody")
    parts = split_tables("A\n\n<table><tr></tr></table>\n\nB")

    assert [section.heading for section in sections] == [None, "Heading"]
    assert [part.is_table for part in parts] == [False, True, False]


def make_document() -> DocumentRecord:
    return DocumentRecord(
        document_id="doc-1",
        blob_name="reports/report.pdf",
        source_url="https://example.test/reports/report.pdf",
        etag="etag-1",
        analyzer_id="prebuilt-documentSearch",
        json_path="outputs/doc-1.json",
        markdown_path=str(Path("outputs/doc-1.md")),
        markdown_chars=100,
        has_tables=True,
        has_figures=False,
        has_images=False,
        page_count=2,
    )
