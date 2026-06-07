import json
from dataclasses import dataclass
from typing import Any, Literal

from angloprojectbundle.integrations.databricks_delta import DeltaTableConfig, validate_identifier

QueryType = Literal["ann", "hybrid"]

DEFAULT_RETURN_COLUMNS = (
    "chunk_id",
    "document_id",
    "content",
    "content_type",
    "source_url",
    "section_heading",
    "page_start",
    "page_end",
    "metadata_json",
)


@dataclass(frozen=True)
class VectorSearchConfig:
    endpoint_name: str
    index_catalog: str
    index_schema: str
    index_name: str
    source_table: DeltaTableConfig
    primary_key: str = "chunk_id"
    embedding_vector_column: str = "embedding"
    embedding_source_column: str = "content"
    pipeline_type: str = "TRIGGERED"

    def __post_init__(self) -> None:
        if not self.endpoint_name:
            raise ValueError("endpoint_name is required")
        validate_identifier("index_catalog", self.index_catalog)
        validate_identifier("index_schema", self.index_schema)
        validate_identifier("index_name", self.index_name)
        validate_identifier("primary_key", self.primary_key)
        validate_identifier("embedding_vector_column", self.embedding_vector_column)
        validate_identifier("embedding_source_column", self.embedding_source_column)

    @property
    def full_index_name(self) -> str:
        return f"{self.index_catalog}.{self.index_schema}.{self.index_name}"


def default_vector_search_config(
    catalog: str = "angloprojectdatabricks",
    schema: str = "rag",
    table: str = "embedded_chunks",
    endpoint_name: str = "anglo_rag_vector_endpoint",
    index_name: str = "embedded_chunks_index",
) -> VectorSearchConfig:
    return VectorSearchConfig(
        endpoint_name=endpoint_name,
        index_catalog=catalog,
        index_schema=schema,
        index_name=index_name,
        source_table=DeltaTableConfig(catalog=catalog, schema=schema, table=table),
    )


@dataclass(frozen=True)
class VectorSearchResult:
    chunk_id: str
    document_id: str
    content: str
    score: float
    content_type: str | None = None
    source_url: str | None = None
    section_heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    metadata: dict[str, Any] | None = None


class DatabricksVectorSearchClient:
    def __init__(self, sdk_client: Any | None = None) -> None:
        self._client = sdk_client or self._create_sdk_client()

    def create_delta_sync_index(self, config: VectorSearchConfig) -> Any:
        return self._client.create_delta_sync_index(
            endpoint_name=config.endpoint_name,
            source_table_name=_unquoted_table_name(config.source_table),
            index_name=config.full_index_name,
            pipeline_type=config.pipeline_type,
            primary_key=config.primary_key,
            embedding_vector_column=config.embedding_vector_column,
            embedding_source_column=config.embedding_source_column,
        )

    def get_index(self, index_name: str) -> Any:
        return self._client.get_index(index_name=index_name)

    def similarity_search(
        self,
        index: Any,
        query_text: str,
        num_results: int = 10,
        query_type: QueryType = "hybrid",
        columns: tuple[str, ...] = DEFAULT_RETURN_COLUMNS,
    ) -> list[VectorSearchResult]:
        response = index.similarity_search(
            query_text=query_text,
            columns=list(columns),
            num_results=num_results,
            query_type=query_type,
        )
        return normalize_similarity_search_results(response=response, columns=columns)

    def vector_search(
        self,
        index: Any,
        query_vector: list[float],
        num_results: int = 10,
        query_type: QueryType = "hybrid",
        columns: tuple[str, ...] = DEFAULT_RETURN_COLUMNS,
    ) -> list[VectorSearchResult]:
        response = index.similarity_search(
            query_vector=query_vector,
            columns=list(columns),
            num_results=num_results,
            query_type=query_type,
        )
        return normalize_similarity_search_results(response=response, columns=columns)

    @staticmethod
    def _create_sdk_client() -> Any:
        from databricks.vector_search.client import VectorSearchClient

        return VectorSearchClient()


def normalize_similarity_search_results(
    response: dict[str, Any],
    columns: tuple[str, ...] = DEFAULT_RETURN_COLUMNS,
) -> list[VectorSearchResult]:
    data_array = response.get("result", {}).get("data_array", [])
    results: list[VectorSearchResult] = []

    for row in data_array:
        row_payload = _row_to_payload(row=row, columns=columns)
        results.append(
            VectorSearchResult(
                chunk_id=str(row_payload["chunk_id"]),
                document_id=str(row_payload["document_id"]),
                content=str(row_payload["content"]),
                score=float(row_payload.get("score", row_payload.get("_score", 0.0))),
                content_type=row_payload.get("content_type"),
                source_url=row_payload.get("source_url"),
                section_heading=row_payload.get("section_heading"),
                page_start=_optional_int(row_payload.get("page_start")),
                page_end=_optional_int(row_payload.get("page_end")),
                metadata=_parse_metadata(row_payload.get("metadata_json")),
            )
        )

    return results


def _row_to_payload(row: Any, columns: tuple[str, ...]) -> dict[str, Any]:
    if isinstance(row, dict):
        return row
    if isinstance(row, list):
        payload = dict(zip(columns, row, strict=False))
        if len(row) > len(columns):
            payload["score"] = row[len(columns)]
        return payload
    raise ValueError("Unsupported Vector Search result row shape")


def _parse_metadata(value: Any) -> dict[str, Any] | None:
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    raise ValueError("Unsupported metadata_json value")


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _unquoted_table_name(config: DeltaTableConfig) -> str:
    return f"{config.catalog}.{config.schema}.{config.table}"
