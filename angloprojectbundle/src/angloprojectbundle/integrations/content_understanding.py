from dataclasses import dataclass
from pathlib import Path
from typing import Any

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.ai.contentunderstanding.models import AnalysisInput
from azure.core.credentials import AzureKeyCredential


@dataclass(frozen=True)
class ContentUnderstandingConfig:
    endpoint: str
    key: str
    analyzer_id: str = "prebuilt-documentSearch"


class ContentUnderstandingDocumentAnalyzer:
    def __init__(self, config: ContentUnderstandingConfig) -> None:
        self._config = config

    @property
    def analyzer_id(self) -> str:
        return self._config.analyzer_id

    def analyze_url(self, file_url: str) -> dict[str, Any]:
        with ContentUnderstandingClient(
            endpoint=self._config.endpoint,
            credential=AzureKeyCredential(self._config.key),
        ) as client:
            poller = client.begin_analyze(
                analyzer_id=self._config.analyzer_id,
                inputs=[AnalysisInput(url=file_url)],
            )
            return poller.result().as_dict()

    def analyze_file(self, file_path: str | Path) -> dict[str, Any]:
        file_path = Path(file_path)

        with ContentUnderstandingClient(
            endpoint=self._config.endpoint,
            credential=AzureKeyCredential(self._config.key),
        ) as client:
            with file_path.open("rb") as file:
                poller = client.begin_analyze_binary(
                    analyzer_id=self._config.analyzer_id,
                    binary_input=file,
                    content_type="application/pdf",
                )
                return poller.result().as_dict()


@dataclass(frozen=True)
class ContentExtraction:
    markdown: str
    table_count: int
    figure_count: int
    image_count: int
    page_count: int
    location_count: int
    bounding_polygon_count: int

    @property
    def markdown_chars(self) -> int:
        return len(self.markdown)

    @property
    def has_tables(self) -> bool:
        return self.table_count > 0

    @property
    def has_figures(self) -> bool:
        return self.figure_count > 0

    @property
    def has_images(self) -> bool:
        return self.image_count > 0

    @property
    def has_location_metadata(self) -> bool:
        return self.location_count > 0

    @property
    def has_bounding_polygons(self) -> bool:
        return self.bounding_polygon_count > 0

    @property
    def is_empty_markdown(self) -> bool:
        return not self.markdown.strip()

    @property
    def is_short_markdown(self) -> bool:
        return 0 < len(self.markdown.strip()) < 500

    @property
    def missing_page_metadata(self) -> bool:
        return self.page_count == 0


def parse_content_understanding_result(result: dict[str, Any]) -> ContentExtraction:
    return ContentExtraction(
        markdown=extract_markdown(result),
        table_count=count_non_empty_keys(result, {"tables", "table"}),
        figure_count=count_non_empty_keys(result, {"figures", "figure", "charts", "chart"}),
        image_count=count_non_empty_keys(result, {"images", "image", "image_document_id"}),
        page_count=count_pages(result),
        location_count=count_non_empty_keys(result, {"locationMetadata", "locations", "spans"}),
        bounding_polygon_count=count_non_empty_keys(result, {"boundingPolygons", "boundingPolygon", "polygon"}),
    )


def extract_markdown(result: dict[str, Any]) -> str:
    markdown = result.get("markdown")
    if isinstance(markdown, str):
        return markdown

    contents = result.get("contents")
    if isinstance(contents, list) and contents:
        first_content = contents[0]
        if isinstance(first_content, dict):
            markdown = first_content.get("markdown")
            if isinstance(markdown, str):
                return markdown

            fields = first_content.get("fields")
            if isinstance(fields, dict):
                field_markdown = _extract_field_value(fields.get("markdown"))
                if field_markdown:
                    return field_markdown

    content = result.get("content")
    if isinstance(content, str):
        return content

    return ""


def count_non_empty_keys(value: Any, keys: set[str]) -> int:
    count = 0

    if isinstance(value, dict):
        for key, child in value.items():
            if key in keys and child:
                count += _metadata_item_count(child)
            count += count_non_empty_keys(child, keys)
    elif isinstance(value, list):
        for item in value:
            count += count_non_empty_keys(item, keys)

    return count


def count_pages(result: dict[str, Any]) -> int:
    pages = result.get("pages")
    if isinstance(pages, list):
        return len(pages)
    if pages:
        return 1
    return count_non_empty_keys(result, {"pageNumber"})


def _metadata_item_count(value: Any) -> int:
    if isinstance(value, list):
        return len(value)
    return 1


def _extract_field_value(value: Any) -> str:
    if isinstance(value, str):
        return value

    if isinstance(value, dict):
        for key in ("valueString", "content"):
            field_value = value.get(key)
            if isinstance(field_value, str):
                return field_value

    return ""
