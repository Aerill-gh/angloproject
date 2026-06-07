import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Any, Literal, Protocol

from angloprojectbundle.integrations.blob_storage import BlobDocument
from angloprojectbundle.integrations.content_understanding import ContentExtraction, parse_content_understanding_result

logger = logging.getLogger(__name__)

DEFAULT_ANALYZER_ID = "prebuilt-documentSearch"
MANIFEST_FILENAME = "manifest.json"
IngestionStatus = Literal["succeeded", "failed", "skipped"]


class DocumentAnalyzer(Protocol):
    def analyze_url(self, file_url: str) -> dict:
        """Analyze a document available at a URL."""


@dataclass(frozen=True)
class IngestionResult:
    document_id: str
    document: BlobDocument
    status: IngestionStatus
    json_path: Path | None
    markdown_path: Path | None
    markdown_chars: int
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"

    @property
    def skipped(self) -> bool:
        return self.status == "skipped"


@dataclass(frozen=True)
class ManifestRecord:
    document_id: str
    blob_name: str
    source_url: str
    etag: str | None
    status: IngestionStatus
    analyzer_id: str
    json_path: str | None
    markdown_path: str | None
    markdown_chars: int
    has_tables: bool
    has_figures: bool
    has_images: bool
    table_count: int
    figure_count: int
    image_count: int
    page_count: int
    location_count: int
    bounding_polygon_count: int
    has_location_metadata: bool
    has_bounding_polygons: bool
    empty_markdown: bool
    short_markdown: bool
    missing_page_metadata: bool
    created_at: str
    updated_at: str
    error: str | None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ManifestRecord":
        return cls(
            document_id=str(payload["document_id"]),
            blob_name=str(payload["blob_name"]),
            source_url=str(payload["source_url"]),
            etag=payload.get("etag"),
            status=_parse_status(payload.get("status")),
            analyzer_id=str(payload["analyzer_id"]),
            json_path=payload.get("json_path"),
            markdown_path=payload.get("markdown_path"),
            markdown_chars=int(payload.get("markdown_chars", 0)),
            has_tables=bool(payload.get("has_tables", False)),
            has_figures=bool(payload.get("has_figures", False)),
            has_images=bool(payload.get("has_images", False)),
            table_count=int(payload.get("table_count", 0)),
            figure_count=int(payload.get("figure_count", 0)),
            image_count=int(payload.get("image_count", 0)),
            page_count=int(payload.get("page_count", 0)),
            location_count=int(payload.get("location_count", 0)),
            bounding_polygon_count=int(payload.get("bounding_polygon_count", 0)),
            has_location_metadata=bool(payload.get("has_location_metadata", False)),
            has_bounding_polygons=bool(payload.get("has_bounding_polygons", False)),
            empty_markdown=bool(payload.get("empty_markdown", False)),
            short_markdown=bool(payload.get("short_markdown", False)),
            missing_page_metadata=bool(payload.get("missing_page_metadata", False)),
            created_at=str(payload["created_at"]),
            updated_at=str(payload["updated_at"]),
            error=payload.get("error"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "blob_name": self.blob_name,
            "source_url": self.source_url,
            "etag": self.etag,
            "status": self.status,
            "analyzer_id": self.analyzer_id,
            "json_path": self.json_path,
            "markdown_path": self.markdown_path,
            "markdown_chars": self.markdown_chars,
            "has_tables": self.has_tables,
            "has_figures": self.has_figures,
            "has_images": self.has_images,
            "table_count": self.table_count,
            "figure_count": self.figure_count,
            "image_count": self.image_count,
            "page_count": self.page_count,
            "location_count": self.location_count,
            "bounding_polygon_count": self.bounding_polygon_count,
            "has_location_metadata": self.has_location_metadata,
            "has_bounding_polygons": self.has_bounding_polygons,
            "empty_markdown": self.empty_markdown,
            "short_markdown": self.short_markdown,
            "missing_page_metadata": self.missing_page_metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error,
        }


def ingest_blob_documents(
    documents: list[BlobDocument],
    analyzer: DocumentAnalyzer,
    output_dir: Path,
    analyzer_id: str = DEFAULT_ANALYZER_ID,
    force: bool = False,
) -> list[IngestionResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest = load_manifest(manifest_path)

    results: list[IngestionResult] = []
    total = len(documents)

    for index, document in enumerate(documents, start=1):
        document_id = document_id_from_blob_name(document.name)
        existing_record = manifest.get(document_id)
        logger.info("Processing document %s/%s: %s", index, total, document.name)

        if not force and should_skip_document(document, existing_record, analyzer_id):
            logger.info("Skipping unchanged document: %s", document.name)
            results.append(
                IngestionResult(
                    document_id=document_id,
                    document=document,
                    status="skipped",
                    json_path=Path(existing_record.json_path) if existing_record and existing_record.json_path else None,
                    markdown_path=Path(existing_record.markdown_path)
                    if existing_record and existing_record.markdown_path
                    else None,
                    markdown_chars=existing_record.markdown_chars if existing_record else 0,
                )
            )
            continue

        try:
            analysis_result = analyzer.analyze_url(document.url)
            extraction = parse_content_understanding_result(analysis_result)

            json_path = output_dir / f"{document_id}.json"
            markdown_path = output_dir / f"{document_id}.md"

            write_json(analysis_result, json_path)
            markdown_path.write_text(extraction.markdown, encoding="utf-8")

            results.append(
                IngestionResult(
                    document_id=document_id,
                    document=document,
                    status="succeeded",
                    json_path=json_path,
                    markdown_path=markdown_path,
                    markdown_chars=extraction.markdown_chars,
                )
            )
            manifest[document_id] = build_manifest_record(
                document=document,
                document_id=document_id,
                analyzer_id=analyzer_id,
                status="succeeded",
                json_path=json_path,
                markdown_path=markdown_path,
                extraction=extraction,
                existing_record=existing_record,
            )
            write_manifest(manifest, manifest_path)
            logger.info("Saved %s and %s", json_path.name, markdown_path.name)
        except Exception as exc:
            logger.exception("Failed to process document: %s", document.name)
            manifest[document_id] = build_manifest_record(
                document=document,
                document_id=document_id,
                analyzer_id=analyzer_id,
                status="failed",
                json_path=None,
                markdown_path=None,
                extraction=empty_extraction(),
                existing_record=existing_record,
                error=str(exc),
            )
            write_manifest(manifest, manifest_path)
            results.append(
                IngestionResult(
                    document_id=document_id,
                    document=document,
                    status="failed",
                    json_path=None,
                    markdown_path=None,
                    markdown_chars=0,
                    error=str(exc),
                )
            )

    return results


def document_id_from_blob_name(blob_name: str) -> str:
    normalized = blob_name.rsplit(".", maxsplit=1)[0]
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", normalized).strip(".-_")
    digest = hashlib.sha256(blob_name.encode("utf-8")).hexdigest()[:10]
    return f"{normalized or 'document'}-{digest}"


def load_manifest(manifest_path: Path) -> dict[str, ManifestRecord]:
    if not manifest_path.exists():
        return {}

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = payload.get("documents", [])
    return {record["document_id"]: ManifestRecord.from_dict(record) for record in records}


def write_manifest(manifest: dict[str, ManifestRecord], manifest_path: Path) -> None:
    payload = {
        "version": 1,
        "documents": [record.to_dict() for record in sorted(manifest.values(), key=lambda item: item.document_id)],
    }
    write_json(payload, manifest_path)


def should_skip_document(
    document: BlobDocument,
    existing_record: ManifestRecord | None,
    analyzer_id: str,
) -> bool:
    if existing_record is None:
        return False
    return (
        existing_record.status == "succeeded"
        and existing_record.etag == document.etag
        and existing_record.analyzer_id == analyzer_id
        and existing_record.json_path is not None
        and existing_record.markdown_path is not None
        and Path(existing_record.json_path).exists()
        and Path(existing_record.markdown_path).exists()
    )


def build_manifest_record(
    document: BlobDocument,
    document_id: str,
    analyzer_id: str,
    status: IngestionStatus,
    json_path: Path | None,
    markdown_path: Path | None,
    extraction: ContentExtraction,
    existing_record: ManifestRecord | None,
    error: str | None = None,
) -> ManifestRecord:
    now = utc_now()

    return ManifestRecord(
        document_id=document_id,
        blob_name=document.name,
        source_url=document.url,
        etag=document.etag,
        status=status,
        analyzer_id=analyzer_id,
        json_path=str(json_path) if json_path else None,
        markdown_path=str(markdown_path) if markdown_path else None,
        markdown_chars=extraction.markdown_chars,
        has_tables=extraction.has_tables,
        has_figures=extraction.has_figures,
        has_images=extraction.has_images,
        table_count=extraction.table_count,
        figure_count=extraction.figure_count,
        image_count=extraction.image_count,
        page_count=extraction.page_count,
        location_count=extraction.location_count,
        bounding_polygon_count=extraction.bounding_polygon_count,
        has_location_metadata=extraction.has_location_metadata,
        has_bounding_polygons=extraction.has_bounding_polygons,
        empty_markdown=extraction.is_empty_markdown,
        short_markdown=extraction.is_short_markdown,
        missing_page_metadata=extraction.missing_page_metadata,
        created_at=existing_record.created_at if existing_record else now,
        updated_at=now,
        error=error,
    )


def empty_extraction() -> ContentExtraction:
    return ContentExtraction(
        markdown="",
        table_count=0,
        figure_count=0,
        image_count=0,
        page_count=0,
        location_count=0,
        bounding_polygon_count=0,
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_status(value: Any) -> IngestionStatus:
    if value in ("succeeded", "failed", "skipped"):
        return value
    raise ValueError(f"Unsupported ingestion status: {value}")


def write_json(payload: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
