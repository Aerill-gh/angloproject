from typing import Any, Protocol

from angloprojectbundle.domain.schema import RetrievalResult, RetrievedContext
from angloprojectbundle.integrations.databricks_vector_search import QueryType, VectorSearchResult
from angloprojectbundle.integrations.embeddings import EmbeddingClient


class VectorSearcher(Protocol):
    def vector_search(
        self,
        index: Any,
        query_vector: list[float],
        num_results: int = 10,
        query_type: QueryType = "hybrid",
    ) -> list[VectorSearchResult]:
        """Search a vector index using an already embedded query vector."""


def retrieve_contexts(
    question: str,
    embedding_client: EmbeddingClient,
    vector_searcher: VectorSearcher,
    vector_index: Any,
    top_k: int = 10,
    query_type: QueryType = "hybrid",
) -> RetrievalResult:
    if top_k < 1:
        raise ValueError("top_k must be positive")

    normalized_question = question.strip()
    if not normalized_question:
        return RetrievalResult(question=question, contexts=[])

    query_vector = embedding_client.embed_texts([normalized_question])[0]
    search_results = vector_searcher.vector_search(
        index=vector_index,
        query_vector=query_vector,
        num_results=top_k,
        query_type=query_type,
    )

    return RetrievalResult(
        question=question,
        contexts=[context_from_search_result(result, index) for index, result in enumerate(search_results, start=1)],
    )


def context_from_search_result(result: VectorSearchResult, citation_index: int) -> RetrievedContext:
    return RetrievedContext(
        citation_label=f"[{citation_index}]",
        chunk_id=result.chunk_id,
        document_id=result.document_id,
        content=result.content,
        score=result.score,
        content_type=result.content_type,
        source_url=result.source_url,
        section_heading=result.section_heading,
        page_start=result.page_start,
        page_end=result.page_end,
        metadata=result.metadata or {},
    )
