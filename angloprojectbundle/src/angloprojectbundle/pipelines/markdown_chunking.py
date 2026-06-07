import json
from pathlib import Path
import re

from angloprojectbundle.domain.schema import ChunkRecord, DocumentRecord

DEFAULT_MAX_CHARS = 1800
TABLE_PATTERN = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def chunk_markdown_document(
    document: DocumentRecord,
    markdown: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[ChunkRecord]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    chunks: list[ChunkRecord] = []
    chunk_index = 0

    for section in split_markdown_sections(markdown):
        for part in split_tables(section.content):
            content = part.content.strip()
            if not content:
                continue

            content_type = "table" if part.is_table else "text"
            text_parts = [content] if part.is_table else split_long_text(content, max_chars)

            for text_part in text_parts:
                chunks.append(
                    ChunkRecord.create(
                        document_id=document.document_id,
                        chunk_index=chunk_index,
                        content=text_part,
                        content_type=content_type,
                        source_url=document.source_url,
                        section_heading=section.heading,
                        metadata={
                            "blob_name": document.blob_name,
                            "analyzer_id": document.analyzer_id,
                            "markdown_path": document.markdown_path,
                        },
                    )
                )
                chunk_index += 1

    return chunks


def write_chunks_jsonl(chunks: list[ChunkRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def read_chunks_jsonl(input_path: Path) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    with input_path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(ChunkRecord.from_dict(json.loads(line)))
    return chunks


class MarkdownSection:
    def __init__(self, heading: str | None, content: str) -> None:
        self.heading = heading
        self.content = content


class MarkdownPart:
    def __init__(self, content: str, is_table: bool) -> None:
        self.content = content
        self.is_table = is_table


def split_markdown_sections(markdown: str) -> list[MarkdownSection]:
    sections: list[MarkdownSection] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    for line in markdown.splitlines():
        heading = parse_heading(line)
        if heading is not None:
            _append_section(sections, current_heading, current_lines)
            current_heading = heading
            current_lines = [line]
        else:
            current_lines.append(line)

    _append_section(sections, current_heading, current_lines)
    return sections


def parse_heading(line: str) -> str | None:
    match = HEADING_PATTERN.match(line)
    if not match:
        return None
    return match.group(2).strip()


def split_tables(markdown: str) -> list[MarkdownPart]:
    parts: list[MarkdownPart] = []
    position = 0

    for match in TABLE_PATTERN.finditer(markdown):
        before = markdown[position : match.start()].strip()
        if before:
            parts.append(MarkdownPart(before, is_table=False))

        parts.append(MarkdownPart(match.group(0).strip(), is_table=True))
        position = match.end()

    after = markdown[position:].strip()
    if after:
        parts.append(MarkdownPart(after, is_table=False))

    return parts


def split_long_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_oversized_paragraph(paragraph, max_chars))
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    words = paragraph.split()
    chunks: list[str] = []
    current = ""

    for word in words:
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)

    return chunks


def _append_section(sections: list[MarkdownSection], heading: str | None, lines: list[str]) -> None:
    content = "\n".join(lines).strip()
    if content:
        sections.append(MarkdownSection(heading=heading, content=content))
