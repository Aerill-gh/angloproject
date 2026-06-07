import hashlib
import json

from angloprojectbundle.integrations.blob_storage import BlobDocument
from angloprojectbundle.pipelines.ingestion import (
    MANIFEST_FILENAME,
    document_id_from_blob_name,
    ingest_blob_documents,
    load_manifest,
)


class FakeAnalyzer:
    calls = 0

    def analyze_url(self, file_url: str) -> dict:
        self.calls += 1
        return {
            "markdown": f"markdown for {file_url}",
            "tables": [{"rowCount": 1}],
            "pages": [{"pageNumber": 1}],
            "figures": [{"caption": "Revenue chart"}],
            "images": [{"id": "image-1"}],
            "locationMetadata": {"pageNumber": 1, "boundingPolygons": [[{"x": 1, "y": 1}]]},
        }


class FailingAnalyzer:
    def analyze_url(self, file_url: str) -> dict:
        raise RuntimeError(f"failed {file_url}")


def test_document_id_from_blob_name_is_filesystem_safe():
    blob_name = "reports/Fiscal Q1 2026.pdf"
    digest = hashlib.sha256(blob_name.encode("utf-8")).hexdigest()[:10]

    assert document_id_from_blob_name(blob_name) == f"reports-Fiscal-Q1-2026-{digest}"


def test_document_id_from_blob_name_avoids_duplicate_file_names():
    first_id = document_id_from_blob_name("reports/2025/report.pdf")
    second_id = document_id_from_blob_name("archive/2025/report.pdf")

    assert first_id != second_id


def test_ingest_blob_documents_writes_json_and_markdown(tmp_path):
    document = BlobDocument(name="reports/example.pdf", url="https://example.test/reports/example.pdf", etag="etag-1")
    document_id = document_id_from_blob_name(document.name)

    results = ingest_blob_documents(
        documents=[document],
        analyzer=FakeAnalyzer(),
        output_dir=tmp_path,
    )

    assert len(results) == 1
    assert results[0].succeeded
    assert (tmp_path / f"{document_id}.json").exists()
    assert (tmp_path / f"{document_id}.md").read_text(encoding="utf-8") == "markdown for https://example.test/reports/example.pdf"

    manifest = load_manifest(tmp_path / MANIFEST_FILENAME)
    assert manifest[document_id].status == "succeeded"
    assert manifest[document_id].etag == "etag-1"
    assert manifest[document_id].has_tables
    assert manifest[document_id].has_figures
    assert manifest[document_id].has_images
    assert manifest[document_id].table_count == 1
    assert manifest[document_id].figure_count == 1
    assert manifest[document_id].image_count == 1
    assert manifest[document_id].page_count == 1
    assert manifest[document_id].has_location_metadata
    assert manifest[document_id].has_bounding_polygons
    assert not manifest[document_id].missing_page_metadata


def test_ingest_blob_documents_skips_unchanged_successful_documents(tmp_path):
    document = BlobDocument(name="reports/example.pdf", url="https://example.test/reports/example.pdf", etag="etag-1")
    analyzer = FakeAnalyzer()

    first_results = ingest_blob_documents(
        documents=[document],
        analyzer=analyzer,
        output_dir=tmp_path,
        analyzer_id="test-analyzer",
    )
    second_results = ingest_blob_documents(
        documents=[document],
        analyzer=analyzer,
        output_dir=tmp_path,
        analyzer_id="test-analyzer",
    )

    assert first_results[0].succeeded
    assert second_results[0].skipped
    assert analyzer.calls == 1


def test_ingest_blob_documents_reprocesses_when_manifest_outputs_are_missing(tmp_path):
    document = BlobDocument(name="reports/example.pdf", url="https://example.test/reports/example.pdf", etag="etag-1")
    analyzer = FakeAnalyzer()
    document_id = document_id_from_blob_name(document.name)

    ingest_blob_documents(
        documents=[document],
        analyzer=analyzer,
        output_dir=tmp_path,
        analyzer_id="test-analyzer",
    )
    (tmp_path / f"{document_id}.md").unlink()

    results = ingest_blob_documents(
        documents=[document],
        analyzer=analyzer,
        output_dir=tmp_path,
        analyzer_id="test-analyzer",
    )

    assert results[0].succeeded
    assert analyzer.calls == 2


def test_ingest_blob_documents_force_reprocesses_unchanged_documents(tmp_path):
    document = BlobDocument(name="reports/example.pdf", url="https://example.test/reports/example.pdf", etag="etag-1")
    analyzer = FakeAnalyzer()

    ingest_blob_documents(
        documents=[document],
        analyzer=analyzer,
        output_dir=tmp_path,
        analyzer_id="test-analyzer",
    )
    results = ingest_blob_documents(
        documents=[document],
        analyzer=analyzer,
        output_dir=tmp_path,
        analyzer_id="test-analyzer",
        force=True,
    )

    assert results[0].succeeded
    assert analyzer.calls == 2


def test_ingest_blob_documents_records_failures_in_manifest(tmp_path):
    document = BlobDocument(name="reports/broken.pdf", url="https://example.test/reports/broken.pdf", etag="etag-2")
    document_id = document_id_from_blob_name(document.name)

    results = ingest_blob_documents(
        documents=[document],
        analyzer=FailingAnalyzer(),
        output_dir=tmp_path,
    )

    manifest_payload = json.loads((tmp_path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    manifest = load_manifest(tmp_path / MANIFEST_FILENAME)

    assert not results[0].succeeded
    assert results[0].status == "failed"
    assert manifest_payload["version"] == 1
    assert manifest[document_id].status == "failed"
    assert "failed https://example.test/reports/broken.pdf" in (manifest[document_id].error or "")
