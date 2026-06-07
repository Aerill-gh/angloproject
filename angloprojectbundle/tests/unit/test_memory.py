import json

import pytest

from angloprojectbundle.domain.schema import MemoryRecord
from angloprojectbundle.integrations.databricks_delta import DeltaTableConfig
from angloprojectbundle.integrations.memory import (
    DatabricksDeltaMemoryStore,
    MemoryRetentionPolicy,
    create_memory_table_sql,
    delete_expired_memory_sql,
    insert_memory_record_sql,
    memory_text,
    memory_vector_search_config,
    select_recent_memory_sql,
)


def test_create_memory_table_sql_enables_change_data_feed():
    sql = create_memory_table_sql(make_table_config())

    assert "CREATE TABLE IF NOT EXISTS `angloproject`.`rag`.`conversation_memory`" in sql
    assert "`session_id` STRING" in sql
    assert "`user_id` STRING" in sql
    assert "`embedding` ARRAY<DOUBLE>" in sql
    assert "`expires_at` TIMESTAMP" in sql
    assert "'delta.enableChangeDataFeed' = 'true'" in sql


def test_select_recent_memory_sql_filters_session_and_limit():
    sql = select_recent_memory_sql(make_table_config(), "session-1", "user-1", 3)

    assert "WHERE session_id = 'session-1'" in sql
    assert "AND user_id = 'user-1'" in sql
    assert "expires_at IS NULL OR expires_at > current_timestamp()" in sql
    assert "ORDER BY created_at DESC" in sql
    assert "LIMIT 3" in sql


def test_select_recent_memory_sql_validates_limit():
    with pytest.raises(ValueError, match="limit"):
        select_recent_memory_sql(make_table_config(), "session-1", "user-1", 0)


def test_insert_memory_record_sql_serializes_metadata():
    record = make_memory_record()

    sql = insert_memory_record_sql(make_table_config(), record)

    assert "INSERT INTO `angloproject`.`rag`.`conversation_memory`" in sql
    assert "'session-1'" in sql
    assert "'user-1'" in sql
    assert "'Revenue increased [1].'" in sql
    assert "array(0.1, 0.2)" in sql
    assert json.dumps({"citations": ["[1]"]}, sort_keys=True) in sql


def test_databricks_delta_memory_store_reads_and_writes_turns():
    spark = FakeSpark()
    store = DatabricksDeltaMemoryStore(
        spark_session=spark,
        table_config=make_table_config(),
        retention_policy=MemoryRetentionPolicy(ttl_days=30),
    )

    store.create_table_if_not_exists()
    written = store.add_turn(
        session_id="session-1",
        user_id="user-1",
        user_message="What happened?",
        assistant_message="Revenue increased [1].",
        summary="Revenue answer",
        embedding=[0.1, 0.2],
        metadata={"citations": ["[1]"]},
    )
    spark.rows = [
        {
            "session_id": "session-1",
            "user_id": "user-1",
            "turn_id": "turn-old",
            "user_message": "Earlier",
            "assistant_message": "Earlier answer",
            "memory_type": "conversation_turn",
            "importance": 0.5,
            "summary": None,
            "embedding": None,
            "created_at": "2026-06-07T00:00:00+00:00",
            "expires_at": None,
            "metadata_json": "{}",
        }
    ]
    turns = store.get_recent_turns("session-1", "user-1", limit=1)

    assert written.session_id == "session-1"
    assert written.user_id == "user-1"
    assert written.expires_at is not None
    assert len(spark.sql_calls) == 3
    assert turns[0].user_message == "Earlier"


def test_delete_expired_memory_sql_targets_expired_rows():
    sql = delete_expired_memory_sql(make_table_config())

    assert "DELETE FROM `angloproject`.`rag`.`conversation_memory`" in sql
    assert "expires_at <= current_timestamp()" in sql


def test_memory_vector_search_config_targets_memory_text_and_embedding():
    config = memory_vector_search_config(
        endpoint_name="memory_endpoint",
        index_catalog="angloproject",
        index_schema="rag",
        index_name="memory_index",
        source_table=make_table_config(),
    )

    assert config.primary_key == "turn_id"
    assert config.embedding_source_column == "memory_text"
    assert config.embedding_vector_column == "embedding"


def test_memory_text_prefers_summary():
    record = make_memory_record()

    assert memory_text(record) == "Revenue answer"


class FakeResult:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def collect(self) -> list[dict]:
        return self._rows


class FakeSpark:
    def __init__(self) -> None:
        self.sql_calls: list[str] = []
        self.rows: list[dict] = []

    def sql(self, statement: str) -> FakeResult:
        self.sql_calls.append(statement)
        return FakeResult(self.rows)


def make_table_config() -> DeltaTableConfig:
    return DeltaTableConfig("angloproject", "rag", "conversation_memory")


def make_memory_record() -> MemoryRecord:
    return MemoryRecord(
        session_id="session-1",
        user_id="user-1",
        turn_id="turn-1",
        user_message="What happened?",
        assistant_message="Revenue increased [1].",
        created_at="2026-06-07T00:00:00+00:00",
        summary="Revenue answer",
        embedding=[0.1, 0.2],
        expires_at="2026-12-01T00:00:00+00:00",
        metadata={"citations": ["[1]"]},
    )
