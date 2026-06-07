from angloprojectbundle.domain.schema import AnswerResult, MemoryRecord, RetrievedContext
from angloprojectbundle.integrations.chat import ChatClient, ChatMessage

INSUFFICIENT_CONTEXT_ANSWER = "I do not have enough retrieved context to answer that reliably."

GROUNDED_ANSWER_SYSTEM_MESSAGE = """\
# Role
You are a careful enterprise RAG assistant for document-grounded question answering.

# Grounding Rules
- Answer only from the retrieved context and relevant conversation memory provided in the user message.
- Do not use outside knowledge, assumptions, or unstated facts.
- If the retrieved context is insufficient, say that you do not have enough information to answer reliably.
- If memory conflicts with retrieved context, prefer retrieved context and mention the conflict briefly.

# Citation Rules
- Cite every factual claim that comes from retrieved context using citation labels exactly as provided, such as [1].
- Use citations inline, immediately after the sentence or clause they support.
- Do not invent citation labels.
- Do not cite conversation memory unless it is also supported by retrieved context.

# Style
- Be concise, direct, and professional.
- Do not mention vector search, embeddings, chunks, prompts, or internal RAG mechanics.
- Preserve important numbers, dates, table values, and named entities exactly as shown in context.
- If the question asks for a list or comparison, use bullets or a compact table when it improves readability.
"""


def generate_answer(
    question: str,
    contexts: list[RetrievedContext],
    chat_client: ChatClient,
    memory: list[MemoryRecord] | None = None,
) -> AnswerResult:
    if not contexts:
        return AnswerResult(
            question=question,
            answer=INSUFFICIENT_CONTEXT_ANSWER,
            citations=[],
            model=chat_client.model,
            contexts_used=[],
            memory_used=memory or [],
        )

    messages = build_grounded_answer_messages(question=question, contexts=contexts, memory=memory or [])
    answer = chat_client.complete(messages)
    return AnswerResult(
        question=question,
        answer=answer,
        citations=[context.citation_label for context in contexts],
        model=chat_client.model,
        contexts_used=contexts,
        memory_used=memory or [],
    )


def build_grounded_answer_messages(
    question: str,
    contexts: list[RetrievedContext],
    memory: list[MemoryRecord],
) -> list[ChatMessage]:
    return [
        {"role": "system", "content": GROUNDED_ANSWER_SYSTEM_MESSAGE},
        {
            "role": "user",
            "content": "\n\n".join(
                [
                    "## User Question",
                    question,
                    "## Relevant Conversation Memory",
                    format_memory(memory),
                    "## Retrieved Context",
                    format_contexts(contexts),
                    "## Required Output",
                    "Answer the user question using only the retrieved context. Include citation labels like [1].",
                ]
            ),
        },
    ]


def format_contexts(contexts: list[RetrievedContext]) -> str:
    if not contexts:
        return "No retrieved context was available."

    blocks: list[str] = []
    for context in contexts:
        location_parts = []
        if context.section_heading:
            location_parts.append(f"section={context.section_heading}")
        if context.page_start is not None:
            page_text = str(context.page_start)
            if context.page_end is not None and context.page_end != context.page_start:
                page_text = f"{context.page_start}-{context.page_end}"
            location_parts.append(f"pages={page_text}")

        location = "; ".join(location_parts) if location_parts else "location=unknown"
        blocks.append(
            "\n".join(
                [
                    f"{context.citation_label} document_id={context.document_id}; chunk_id={context.chunk_id}; {location}",
                    context.content,
                ]
            )
        )
    return "\n\n".join(blocks)


def format_memory(memory: list[MemoryRecord]) -> str:
    if not memory:
        return "No prior conversation memory was available."
    return "\n\n".join(
        f"- User: {record.user_message}\n  Assistant: {record.assistant_message}" for record in memory
    )
