from angloprojectbundle.domain.schema import MemoryRecord, RetrievedContext
from angloprojectbundle.pipelines.answer_generation import (
    GROUNDED_ANSWER_SYSTEM_MESSAGE,
    build_grounded_answer_messages,
    generate_answer,
)


def test_system_message_is_structured_and_grounding_focused():
    assert "# Role" in GROUNDED_ANSWER_SYSTEM_MESSAGE
    assert "# Grounding Rules" in GROUNDED_ANSWER_SYSTEM_MESSAGE
    assert "# Citation Rules" in GROUNDED_ANSWER_SYSTEM_MESSAGE
    assert "Do not use outside knowledge" in GROUNDED_ANSWER_SYSTEM_MESSAGE
    assert "Do not invent citation labels" in GROUNDED_ANSWER_SYSTEM_MESSAGE


def test_build_grounded_answer_messages_includes_contexts_memory_and_citations():
    messages = build_grounded_answer_messages(
        question="What happened to revenue?",
        contexts=[make_context()],
        memory=[make_memory()],
    )

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "## User Question" in messages[1]["content"]
    assert "What happened to revenue?" in messages[1]["content"]
    assert "[1] document_id=doc-1; chunk_id=chunk-1" in messages[1]["content"]
    assert "User: Earlier question" in messages[1]["content"]


def test_generate_answer_does_not_call_chat_client_without_contexts():
    chat_client = FakeChatClient(answer="unused")

    result = generate_answer(
        question="What happened?",
        contexts=[],
        chat_client=chat_client,
        memory=[make_memory()],
    )

    assert "do not have enough retrieved context" in result.answer
    assert result.citations == []
    assert chat_client.messages == []
    assert result.memory_used == [make_memory()]


def test_generate_answer_calls_chat_client_and_returns_citations():
    chat_client = FakeChatClient(answer="Revenue increased [1].")

    result = generate_answer(
        question="What happened to revenue?",
        contexts=[make_context()],
        chat_client=chat_client,
        memory=[],
    )

    assert result.answer == "Revenue increased [1]."
    assert result.citations == ["[1]"]
    assert result.model == "gpt-4o"
    assert len(chat_client.messages) == 2


class FakeChatClient:
    model = "gpt-4o"

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages: list[dict[str, str]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.answer


def make_context() -> RetrievedContext:
    return RetrievedContext(
        citation_label="[1]",
        chunk_id="chunk-1",
        document_id="doc-1",
        content="Revenue increased by 12%.",
        score=0.9,
        source_url="https://example.test/report.pdf",
        section_heading="Financials",
        page_start=1,
        page_end=2,
    )


def make_memory() -> MemoryRecord:
    return MemoryRecord(
        session_id="session-1",
        user_id="user-1",
        turn_id="turn-1",
        user_message="Earlier question",
        assistant_message="Earlier answer",
        created_at="2026-06-07T00:00:00+00:00",
    )
