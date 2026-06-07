import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import uuid4

from angloprojectbundle.domain.schema import MemoryRecord
from angloprojectbundle.integrations.databricks_delta import DeltaTableConfig, quote_identifier, sql_string
from angloprojectbundle.integrations.databricks_vector_search import VectorSearchConfig

MEMORY_SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("session_id", "STRING", "Conversation/session identifier."),
    ("user_id", "STRING", "End user identifier used for memory access control."),
    ("turn_id", "STRING", "Unique turn identifier."),
    ("user_message", "STRING", "User message text."),
    ("assistant_message", "STRING", "Assistant answer text."),
    ("memory_text", "STRING", "Text representation used for semantic memory retrieval."),
    ("memory_type", "STRING", "Memory category such as conversation_turn or summary."),
    ("importance", "DOUBLE", "Memory importance score from 0.0 to 1.0."),
    ("summary", "STRING", "Optional compacted memory summary."),
    ("embedding", "ARRAY<DOUBLE>", "Optional semantic memory embedding."),
    ("created_at", "TIMESTAMP", "UTC timestamp when the memory was written."),
    ("expires_at", "TIMESTAMP", "Optional retention expiry timestamp."),
    ("metadata_json", "STRING", "Additional memory metadata serialized as JSON."),
)


@dataclass(frozen=True)
class MemoryRetentionPolicy:
    ttl_days: int | None = 180
    max_recent_turns: int = 5

    def __post_init__(self) -> None:
        if self.ttl_days is not None and self.ttl_days < 1:
            raise ValueError("ttl_days must be positive")
        if self.max_recent_turns < 1:
            raise ValueError("max_recent_turns must be positive")


class MemoryStore(Protocol):
    def get_recent_turns(self, session_id: str, user_id: str, limit: int = 5) -> list[MemoryRecord]:
        """Return recent conversation turns for a session."""

    def get_relevant_memories(
        self,
        session_id: str,
        user_id: str,
        query_vector: list[float] | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Return memories relevant to a query. Implementations may use vector search or recent fallback."""

    def add_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_message: str,
        summary: str | None = None,
        embedding: list[float] | None = None,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Persist one conversation turn."""


class DatabricksDeltaMemoryStore:
    def __init__(
        self,
        spark_session: Any,
        table_config: DeltaTableConfig,
        retention_policy: MemoryRetentionPolicy | None = None,
    ) -> None:
        self._spark = spark_session
        self._table_config = table_config
        self._retention_policy = retention_policy or MemoryRetentionPolicy()

    def create_table_if_not_exists(self) -> None:
        self._spark.sql(create_memory_table_sql(self._table_config))

    def get_recent_turns(self, session_id: str, user_id: str, limit: int = 5) -> list[MemoryRecord]:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = self._spark.sql(select_recent_memory_sql(self._table_config, session_id, user_id, limit)).collect()
        return [memory_record_from_row(row) for row in reversed(rows)]

    def get_relevant_memories(
        self,
        session_id: str,
        user_id: str,
        query_vector: list[float] | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        return self.get_recent_turns(session_id=session_id, user_id=user_id, limit=limit)

    def add_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_message: str,
        summary: str | None = None,
        embedding: list[float] | None = None,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        record = MemoryRecord(
            session_id=session_id,
            user_id=user_id,
            turn_id=str(uuid4()),
            user_message=user_message,
            assistant_message=assistant_message,
            created_at=utc_now(),
            summary=summary,
            embedding=embedding,
            expires_at=expires_at or default_expires_at(self._retention_policy),
            metadata=metadata or {},
        )
        self._spark.sql(insert_memory_record_sql(self._table_config, record))
        return record

    def delete_expired_memories(self) -> None:
        self._spark.sql(delete_expired_memory_sql(self._table_config))


def memory_vector_search_config(
    endpoint_name: str,
    index_catalog: str,
    index_schema: str,
    index_name: str,
    source_table: DeltaTableConfig,
) -> VectorSearchConfig:
    return VectorSearchConfig(
        endpoint_name=endpoint_name,
        index_catalog=index_catalog,
        index_schema=index_schema,
        index_name=index_name,
        source_table=source_table,
        primary_key="turn_id",
        embedding_vector_column="embedding",
        embedding_source_column="memory_text",
    )


def create_memory_table_sql(config: DeltaTableConfig) -> str:
    columns = ",\n  ".join(
        f"{quote_identifier(name)} {data_type} COMMENT {sql_string(comment)}"
        for name, data_type, comment in MEMORY_SCHEMA
    )
    return (
        f"CREATE TABLE IF NOT EXISTS {config.full_name} (\n"
        f"  {columns}\n"
        ") USING DELTA\n"
        "TBLPROPERTIES (\n"
        "  'delta.enableChangeDataFeed' = 'true'\n"
        ")"
    )


def select_recent_memory_sql(config: DeltaTableConfig, session_id: str, user_id: str, limit: int) -> str:
    if limit < 1:
        raise ValueError("limit must be positive")
    return (
        "SELECT session_id, user_id, turn_id, user_message, assistant_message, memory_type, importance, summary, "
        "embedding, created_at, expires_at, metadata_json\n"
        f"FROM {config.full_name}\n"
        f"WHERE session_id = {sql_string(session_id)}\n"
        f"  AND user_id = {sql_string(user_id)}\n"
        "  AND (expires_at IS NULL OR expires_at > current_timestamp())\n"
        "ORDER BY created_at DESC\n"
        f"LIMIT {limit}"
    )


def insert_memory_record_sql(config: DeltaTableConfig, record: MemoryRecord) -> str:
    metadata_json = json.dumps(record.metadata, ensure_ascii=False, sort_keys=True)
    embedding_sql = "NULL" if record.embedding is None else f"array({', '.join(str(float(v)) for v in record.embedding)})"
    return (
        f"INSERT INTO {config.full_name} "
        "(session_id, user_id, turn_id, user_message, assistant_message, memory_text, memory_type, importance, "
        "summary, embedding, created_at, expires_at, metadata_json)\n"
        "VALUES ("
        f"{sql_string(record.session_id)}, "
        f"{sql_string(record.user_id)}, "
        f"{sql_string(record.turn_id)}, "
        f"{sql_string(record.user_message)}, "
        f"{sql_string(record.assistant_message)}, "
        f"{sql_string(memory_text(record))}, "
        f"{sql_string(record.memory_type)}, "
        f"{record.importance}, "
        f"{sql_string(record.summary) if record.summary else 'NULL'}, "
        f"{embedding_sql}, "
        f"TIMESTAMP {sql_string(record.created_at)}, "
        f"{'NULL' if record.expires_at is None else 'TIMESTAMP ' + sql_string(record.expires_at)}, "
        f"{sql_string(metadata_json)}"
        ")"
    )


def delete_expired_memory_sql(config: DeltaTableConfig) -> str:
    return f"DELETE FROM {config.full_name}\nWHERE expires_at IS NOT NULL AND expires_at <= current_timestamp()"


def memory_record_from_row(row: Any) -> MemoryRecord:
    metadata_json = _get_row_value(row, "metadata_json") or "{}"
    return MemoryRecord(
        session_id=str(_get_row_value(row, "session_id")),
        user_id=str(_get_row_value(row, "user_id")),
        turn_id=str(_get_row_value(row, "turn_id")),
        user_message=str(_get_row_value(row, "user_message")),
        assistant_message=str(_get_row_value(row, "assistant_message")),
        memory_type=str(_get_row_value(row, "memory_type") or "conversation_turn"),
        importance=float(_get_row_value(row, "importance") or 0.5),
        summary=_get_row_value(row, "summary"),
        embedding=_get_row_value(row, "embedding"),
        created_at=str(_get_row_value(row, "created_at")),
        expires_at=_get_row_value(row, "expires_at"),
        metadata=json.loads(metadata_json),
    )


def memory_text(record: MemoryRecord) -> str:
    if record.summary:
        return record.summary
    return f"User: {record.user_message}\nAssistant: {record.assistant_message}"


def default_expires_at(policy: MemoryRetentionPolicy) -> str | None:
    if policy.ttl_days is None:
        return None
    return (datetime.now(timezone.utc) + timedelta(days=policy.ttl_days)).isoformat()


def _get_row_value(row: Any, name: str) -> Any:
    if isinstance(row, dict):
        return row[name]
    if hasattr(row, "asDict"):
        return row.asDict()[name]
    return getattr(row, name)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
