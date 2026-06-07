import json
import re
from dataclasses import dataclass
from typing import Any

from angloprojectbundle.domain.schema import EmbeddedChunkRecord

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

EMBEDDED_CHUNKS_SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("chunk_id", "STRING", "Stable primary key for the chunk."),
    ("document_id", "STRING", "Stable source document identifier."),
    ("chunk_index", "BIGINT", "Chunk order within the source document."),
    ("content", "STRING", "Chunk text used for retrieval and generation."),
    ("content_type", "STRING", "Chunk modality/type such as text, table, or image_summary."),
    ("source_url", "STRING", "Source document URL."),
    ("content_hash", "STRING", "SHA-256 hash of chunk content."),
    ("embedding", "ARRAY<DOUBLE>", "Embedding vector."),
    ("embedding_model", "STRING", "Embedding deployment or model name."),
    ("embedding_dimensions", "BIGINT", "Embedding vector dimension count."),
    ("embedded_at", "TIMESTAMP", "UTC timestamp when embedding was created."),
    ("section_heading", "STRING", "Nearest Markdown section heading when available."),
    ("page_start", "BIGINT", "First page number represented by the chunk when available."),
    ("page_end", "BIGINT", "Last page number represented by the chunk when available."),
    ("metadata_json", "STRING", "Additional chunk metadata serialized as JSON."),
)


@dataclass(frozen=True)
class DeltaTableConfig:
    catalog: str
    schema: str
    table: str

    def __post_init__(self) -> None:
        validate_identifier("catalog", self.catalog)
        validate_identifier("schema", self.schema)
        validate_identifier("table", self.table)

    @property
    def full_name(self) -> str:
        return ".".join([quote_identifier(self.catalog), quote_identifier(self.schema), quote_identifier(self.table)])

    @property
    def schema_full_name(self) -> str:
        return ".".join([quote_identifier(self.catalog), quote_identifier(self.schema)])


def create_schema_sql(config: DeltaTableConfig) -> str:
    return f"CREATE SCHEMA IF NOT EXISTS {config.schema_full_name}"


def create_embedded_chunks_table_sql(config: DeltaTableConfig) -> str:
    columns = ",\n  ".join(
        f"{quote_identifier(name)} {data_type} COMMENT {sql_string(comment)}"
        for name, data_type, comment in EMBEDDED_CHUNKS_SCHEMA
    )
    return (
        f"CREATE TABLE IF NOT EXISTS {config.full_name} (\n"
        f"  {columns}\n"
        ") USING DELTA\n"
        "TBLPROPERTIES (\n"
        "  'delta.enableChangeDataFeed' = 'true'\n"
        ")"
    )


def create_embedded_chunks_setup_sql(config: DeltaTableConfig) -> list[str]:
    return [
        create_schema_sql(config),
        create_embedded_chunks_table_sql(config),
    ]


def enable_change_data_feed_sql(config: DeltaTableConfig) -> str:
    return (
        f"ALTER TABLE {config.full_name}\n"
        "SET TBLPROPERTIES (\n"
        "  'delta.enableChangeDataFeed' = 'true'\n"
        ")"
    )


def embedded_chunk_to_delta_row(record: EmbeddedChunkRecord) -> dict[str, Any]:
    return {
        "chunk_id": record.chunk_id,
        "document_id": record.document_id,
        "chunk_index": record.chunk_index,
        "content": record.content,
        "content_type": record.content_type,
        "source_url": record.source_url,
        "content_hash": record.content_hash,
        "embedding": record.embedding,
        "embedding_model": record.embedding_model,
        "embedding_dimensions": record.embedding_dimensions,
        "embedded_at": record.embedded_at,
        "section_heading": record.section_heading,
        "page_start": record.page_start,
        "page_end": record.page_end,
        "metadata_json": json.dumps(record.metadata, ensure_ascii=False, sort_keys=True),
    }


def embedded_chunks_to_delta_rows(records: list[EmbeddedChunkRecord]) -> list[dict[str, Any]]:
    return [embedded_chunk_to_delta_row(record) for record in records]


def quote_identifier(identifier: str) -> str:
    validate_identifier("identifier", identifier)
    return f"`{identifier}`"


def validate_identifier(name: str, value: str) -> None:
    if not IDENTIFIER_PATTERN.match(value):
        raise ValueError(f"{name} must be a valid SQL identifier")


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
