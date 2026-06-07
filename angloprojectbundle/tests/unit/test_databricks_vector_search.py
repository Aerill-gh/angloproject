import pytest

from angloprojectbundle.integrations.databricks_delta import DeltaTableConfig
from angloprojectbundle.integrations.databricks_vector_search import (
    DEFAULT_RETURN_COLUMNS,
    DatabricksVectorSearchClient,
    VectorSearchConfig,
    default_vector_search_config,
    normalize_similarity_search_results,
)


def test_vector_search_config_builds_full_index_name():
    config = make_config()

    assert config.full_index_name == "angloproject.rag.embedded_chunks_index"


def test_vector_search_config_accepts_endpoint_id_values():
    config = VectorSearchConfig(
        endpoint_name="5b43f5fc-88ce-44ba-a650-c8c9858fdd62",
        index_catalog="angloproject",
        index_schema="rag",
        index_name="embedded_chunks_index",
        source_table=DeltaTableConfig("angloproject", "rag", "embedded_chunks"),
    )

    assert config.endpoint_name == "5b43f5fc-88ce-44ba-a650-c8c9858fdd62"


def test_vector_search_config_rejects_empty_endpoint_name():
    with pytest.raises(ValueError, match="endpoint_name"):
        VectorSearchConfig(
            endpoint_name="",
            index_catalog="angloproject",
            index_schema="rag",
            index_name="embedded_chunks_index",
            source_table=DeltaTableConfig("angloproject", "rag", "embedded_chunks"),
        )


def test_default_vector_search_config_uses_table_and_index_defaults():
    config = default_vector_search_config(endpoint_name="5b43f5fc-88ce-44ba-a650-c8c9858fdd62")

    assert config.endpoint_name == "5b43f5fc-88ce-44ba-a650-c8c9858fdd62"
    assert config.source_table.table == "embedded_chunks"
    assert config.index_name == "embedded_chunks_index"


def test_create_delta_sync_index_passes_expected_parameters():
    sdk_client = FakeVectorSearchSdkClient()
    client = DatabricksVectorSearchClient(sdk_client=sdk_client)

    client.create_delta_sync_index(make_config())

    assert sdk_client.created_indexes == [
        {
            "endpoint_name": "rag_vector_endpoint",
            "source_table_name": "angloproject.rag.embedded_chunks",
            "index_name": "angloproject.rag.embedded_chunks_index",
            "pipeline_type": "TRIGGERED",
            "primary_key": "chunk_id",
            "embedding_vector_column": "embedding",
            "embedding_source_column": "content",
        }
    ]


def test_similarity_search_normalizes_list_rows():
    index = FakeVectorSearchIndex()
    client = DatabricksVectorSearchClient(sdk_client=FakeVectorSearchSdkClient(index=index))

    results = client.similarity_search(index=index, query_text="revenue", num_results=2, query_type="hybrid")

    assert index.requests == [
        {
            "query_text": "revenue",
            "columns": list(DEFAULT_RETURN_COLUMNS),
            "num_results": 2,
            "query_type": "hybrid",
        }
    ]
    assert len(results) == 1
    assert results[0].chunk_id == "chunk-1"
    assert results[0].document_id == "doc-1"
    assert results[0].score == 0.98
    assert results[0].metadata == {"source": "markdown"}


def test_vector_search_uses_query_vector():
    index = FakeVectorSearchIndex()
    client = DatabricksVectorSearchClient(sdk_client=FakeVectorSearchSdkClient(index=index))

    results = client.vector_search(index=index, query_vector=[0.1, 0.2], num_results=3, query_type="ann")

    assert index.requests == [
        {
            "query_vector": [0.1, 0.2],
            "columns": list(DEFAULT_RETURN_COLUMNS),
            "num_results": 3,
            "query_type": "ann",
        }
    ]
    assert results[0].chunk_id == "chunk-1"


def test_normalize_similarity_search_results_supports_dict_rows():
    response = {
        "result": {
            "data_array": [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "content": "Revenue increased.",
                    "score": 0.9,
                    "metadata_json": {"source": "markdown"},
                }
            ]
        }
    }

    results = normalize_similarity_search_results(response)

    assert results[0].content == "Revenue increased."
    assert results[0].metadata == {"source": "markdown"}


def test_normalize_similarity_search_results_handles_empty_results():
    assert normalize_similarity_search_results({"result": {"data_array": []}}) == []


class FakeVectorSearchSdkClient:
    def __init__(self, index: "FakeVectorSearchIndex | None" = None) -> None:
        self.created_indexes: list[dict] = []
        self.index = index or FakeVectorSearchIndex()

    def create_delta_sync_index(self, **kwargs):
        self.created_indexes.append(kwargs)
        return self.index

    def get_index(self, index_name: str):
        return self.index


class FakeVectorSearchIndex:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def similarity_search(self, columns: list[str], num_results: int, query_type: str, **kwargs):
        self.requests.append({"columns": columns, "num_results": num_results, "query_type": query_type, **kwargs})
        return {
            "result": {
                "data_array": [
                    [
                        "chunk-1",
                        "doc-1",
                        "Revenue increased.",
                        "text",
                        "https://example.test/report.pdf",
                        "Financials",
                        1,
                        2,
                        '{"source": "markdown"}',
                        0.98,
                    ]
                ]
            }
        }


def make_config() -> VectorSearchConfig:
    return VectorSearchConfig(
        endpoint_name="rag_vector_endpoint",
        index_catalog="angloproject",
        index_schema="rag",
        index_name="embedded_chunks_index",
        source_table=DeltaTableConfig("angloproject", "rag", "embedded_chunks"),
    )
