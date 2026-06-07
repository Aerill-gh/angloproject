import pytest

from angloprojectbundle.integrations.databricks_vector_search import VectorSearchResult
from angloprojectbundle.pipelines.retrieval import retrieve_contexts


def test_retrieve_contexts_embeds_question_and_returns_citation_contexts():
    embedding_client = FakeEmbeddingClient()
    vector_searcher = FakeVectorSearcher(
        results=[
            VectorSearchResult(
                chunk_id="chunk-1",
                document_id="doc-1",
                content="Revenue increased.",
                score=0.98,
                content_type="text",
                source_url="https://example.test/report.pdf",
                section_heading="Financials",
                page_start=1,
                page_end=2,
                metadata={"source": "markdown"},
            )
        ]
    )

    result = retrieve_contexts(
        question=" What happened to revenue? ",
        embedding_client=embedding_client,
        vector_searcher=vector_searcher,
        vector_index="fake-index",
        top_k=5,
        query_type="hybrid",
    )

    assert embedding_client.requests == [["What happened to revenue?"]]
    assert vector_searcher.requests == [
        {
            "index": "fake-index",
            "query_vector": [25.0, 1.0],
            "num_results": 5,
            "query_type": "hybrid",
        }
    ]
    assert result.has_contexts
    assert result.contexts[0].citation_label == "[1]"
    assert result.contexts[0].content == "Revenue increased."
    assert result.contexts[0].metadata == {"source": "markdown"}


def test_retrieve_contexts_handles_empty_question_without_embedding():
    embedding_client = FakeEmbeddingClient()
    vector_searcher = FakeVectorSearcher(results=[])

    result = retrieve_contexts(
        question=" ",
        embedding_client=embedding_client,
        vector_searcher=vector_searcher,
        vector_index="fake-index",
    )

    assert not result.has_contexts
    assert embedding_client.requests == []
    assert vector_searcher.requests == []


def test_retrieve_contexts_handles_empty_search_results():
    result = retrieve_contexts(
        question="What happened?",
        embedding_client=FakeEmbeddingClient(),
        vector_searcher=FakeVectorSearcher(results=[]),
        vector_index="fake-index",
    )

    assert result.question == "What happened?"
    assert result.contexts == []
    assert not result.has_contexts


def test_retrieve_contexts_validates_top_k():
    with pytest.raises(ValueError, match="top_k"):
        retrieve_contexts(
            question="What happened?",
            embedding_client=FakeEmbeddingClient(),
            vector_searcher=FakeVectorSearcher(results=[]),
            vector_index="fake-index",
            top_k=0,
        )


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.requests.append(texts)
        return [[float(len(texts[0])), 1.0]]


class FakeVectorSearcher:
    def __init__(self, results: list[VectorSearchResult]) -> None:
        self.results = results
        self.requests: list[dict] = []

    def vector_search(self, index, query_vector: list[float], num_results: int = 10, query_type: str = "hybrid"):
        self.requests.append(
            {
                "index": index,
                "query_vector": query_vector,
                "num_results": num_results,
                "query_type": query_type,
            }
        )
        return self.results
