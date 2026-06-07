import argparse
import logging
from pathlib import Path

from angloprojectbundle.config import get_settings
from angloprojectbundle.integrations.blob_storage import BlobStorageClient
from angloprojectbundle.integrations.content_understanding import (
    ContentUnderstandingConfig,
    ContentUnderstandingDocumentAnalyzer,
)
from angloprojectbundle.pipelines.ingestion import ingest_blob_documents


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    blob_storage = BlobStorageClient(settings.blob_container_url)
    analyzer_config = ContentUnderstandingConfig(
        endpoint=settings.content_understanding_endpoint,
        key=settings.content_understanding_key,
    )
    analyzer = ContentUnderstandingDocumentAnalyzer(analyzer_config)

    documents = blob_storage.list_pdf_documents()
    results = ingest_blob_documents(
        documents=documents,
        analyzer=analyzer,
        output_dir=args.output_dir or settings.output_dir,
        analyzer_id=analyzer_config.analyzer_id,
        force=args.force,
    )

    succeeded = sum(result.succeeded for result in results)
    skipped = sum(result.skipped for result in results)
    failed = len(results) - succeeded - skipped
    logging.info("Done. Processed=%s succeeded=%s skipped=%s failed=%s", len(results), succeeded, skipped, failed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Blob PDF documents with Azure AI Content Understanding.")
    parser.add_argument("--output-dir", type=Path, help="Directory for JSON, Markdown, and manifest outputs.")
    parser.add_argument("--force", action="store_true", help="Reprocess documents even when the manifest says unchanged.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
