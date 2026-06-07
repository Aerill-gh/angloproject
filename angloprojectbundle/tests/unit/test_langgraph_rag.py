from angloprojectbundle.domain.schema import MemoryRecord, RetrievalResult, RetrievedContext
from angloprojectbundle.pipelines.langgraph_rag import build_rag_graph


def test_langgraph_rag_loads_memory_retrieves_answers_and_saves_turn():
    memory_store = FakeMemoryStore(
        turns=[
            MemoryRecord(
                session_id="session-1",
                user_id="user-1",
                turn_id="turn-1",
                user_message="Earlier question",
                assistant_message="Earlier answer",
                created_at="2026-06-07T00:00:00+00:00",
            )
        ]
    )
    retriever = FakeRetriever()
    chat_client = FakeChatClient(answer="Revenue increased [1].")
    graph = build_rag_graph(
        retriever=retriever,
        chat_client=chat_client,
        memory_store=memory_store,
        memory_limit=2,
    )

    state = graph.invoke({"session_id": "session-1", "user_id": "user-1", "question": "What happened to revenue?"})

    assert retriever.questions == ["What happened to revenue?"]
    assert state["answer_result"].answer == "Revenue increased [1]."
    assert state["answer_result"].memory_used == memory_store.turns
    assert memory_store.saved_turns == [
        {
            "session_id": "session-1",
            "user_id": "user-1",
            "user_message": "What happened to revenue?",
            "assistant_message": "Revenue increased [1].",
            "metadata": {"citations": ["[1]"], "model": "gpt-4o", "context_count": 1},
        }
    ]


class FakeRetriever:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def __call__(self, question: str) -> RetrievalResult:
        self.questions.append(question)
        return RetrievalResult(
            question=question,
            contexts=[
                RetrievedContext(
                    citation_label="[1]",
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    content="Revenue increased by 12%.",
                    score=0.9,
                )
            ],
        )


class FakeChatClient:
    model = "gpt-4o"

    def __init__(self, answer: str) -> None:
        self.answer = answer

    def complete(self, messages: list[dict[str, str]]) -> str:
        return self.answer


class FakeMemoryStore:
    def __init__(self, turns: list[MemoryRecord]) -> None:
        self.turns = turns
        self.saved_turns: list[dict] = []

    def get_recent_turns(self, session_id: str, user_id: str, limit: int = 5) -> list[MemoryRecord]:
        return self.turns[:limit]

    def get_relevant_memories(
        self,
        session_id: str,
        user_id: str,
        query_vector: list[float] | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        return self.turns[:limit]

    def add_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_message: str,
        summary: str | None = None,
        embedding: list[float] | None = None,
        expires_at: str | None = None,
        metadata: dict | None = None,
    ) -> MemoryRecord:
        self.saved_turns.append(
            {
                "session_id": session_id,
                "user_id": user_id,
                "user_message": user_message,
                "assistant_message": assistant_message,
                "metadata": metadata or {},
            }
        )
        return MemoryRecord(
            session_id=session_id,
            user_id=user_id,
            turn_id="saved-turn",
            user_message=user_message,
            assistant_message=assistant_message,
            created_at="2026-06-07T00:00:00+00:00",
            metadata=metadata or {},
        )
