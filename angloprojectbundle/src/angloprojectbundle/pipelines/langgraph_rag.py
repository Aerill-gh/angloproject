from typing import Any, NotRequired, Protocol, TypedDict

from langgraph.graph import END, StateGraph

from angloprojectbundle.domain.schema import AnswerResult, MemoryRecord, RetrievalResult
from angloprojectbundle.integrations.chat import ChatClient
from angloprojectbundle.integrations.memory import MemoryStore
from angloprojectbundle.pipelines.answer_generation import generate_answer


class Retriever(Protocol):
    def __call__(self, question: str) -> RetrievalResult:
        """Return retrieved contexts for the question."""


class RAGGraphState(TypedDict):
    session_id: str
    user_id: str
    question: str
    memory: NotRequired[list[MemoryRecord]]
    retrieval_result: NotRequired[RetrievalResult]
    answer_result: NotRequired[AnswerResult]


def build_rag_graph(
    retriever: Retriever,
    chat_client: ChatClient,
    memory_store: MemoryStore,
    memory_limit: int = 5,
) -> Any:
    graph = StateGraph(RAGGraphState)

    def load_memory(state: RAGGraphState) -> dict[str, Any]:
        return {
            "memory": memory_store.get_relevant_memories(
                session_id=state["session_id"],
                user_id=state["user_id"],
                query_vector=None,
                limit=memory_limit,
            )
        }

    def retrieve(state: RAGGraphState) -> dict[str, Any]:
        return {"retrieval_result": retriever(state["question"])}

    def answer(state: RAGGraphState) -> dict[str, Any]:
        retrieval_result = state["retrieval_result"]
        return {
            "answer_result": generate_answer(
                question=state["question"],
                contexts=retrieval_result.contexts,
                chat_client=chat_client,
                memory=state.get("memory", []),
            )
        }

    def save_memory(state: RAGGraphState) -> dict[str, Any]:
        answer_result = state["answer_result"]
        memory_store.add_turn(
            session_id=state["session_id"],
            user_id=state["user_id"],
            user_message=state["question"],
            assistant_message=answer_result.answer,
            metadata={
                "citations": answer_result.citations,
                "model": answer_result.model,
                "context_count": len(answer_result.contexts_used),
            },
        )
        return {}

    graph.add_node("load_memory", load_memory)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("save_memory", save_memory)

    graph.set_entry_point("load_memory")
    graph.add_edge("load_memory", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "save_memory")
    graph.add_edge("save_memory", END)

    return graph.compile()
