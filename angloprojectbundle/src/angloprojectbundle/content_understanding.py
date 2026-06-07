import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.ai.contentunderstanding.models import AnalysisInput
from azure.core.credentials import AzureKeyCredential


@dataclass
class ContentUnderstandingConfig:
    endpoint: str
    key: str
    analyzer_id: str = "prebuilt-documentSearch"


def analyze_url(
    file_url: str,
    config: ContentUnderstandingConfig,
) -> dict[str, Any]:
    with ContentUnderstandingClient(
        endpoint=config.endpoint,
        credential=AzureKeyCredential(config.key),
    ) as client:
        poller = client.begin_analyze(
            analyzer_id=config.analyzer_id,
            inputs=[AnalysisInput(url=file_url)],
        )

        result = poller.result()
        return result.as_dict()


def extract_markdown(result: dict[str, Any]) -> str:
    # Try common Content Understanding shapes
    if "markdown" in result:
        return result["markdown"] or ""

    contents = result.get("contents", [])
    if contents:
        first = contents[0]
        if "markdown" in first:
            return first["markdown"] or ""

        fields = first.get("fields", {})
        if "markdown" in fields:
            value = fields["markdown"]
            if isinstance(value, dict):
                return value.get("valueString", "") or value.get("content", "")
            return str(value)

    # Fallback: show extracted content if present
    if "content" in result:
        return result["content"] or ""

    return ""


def save_result(
    result: dict[str, Any],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def analyze_file(
    file_path: str | Path,
    config: ContentUnderstandingConfig,
) -> dict[str, Any]:
    file_path = Path(file_path)

    with ContentUnderstandingClient(
        endpoint=config.endpoint,
        credential=AzureKeyCredential(config.key),
    ) as client:
        with file_path.open("rb") as f:
            poller = client.begin_analyze_binary(
                analyzer_id=config.analyzer_id,
                binary_input=f,
                content_type="application/pdf",
            )

            result = poller.result()
            return result.as_dict()