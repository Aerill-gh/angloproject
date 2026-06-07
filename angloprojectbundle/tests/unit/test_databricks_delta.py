import pytest

from angloprojectbundle.domain.schema import ChunkRecord, EmbeddedChunkRecord
from angloprojectbundle.integrations.databricks_delta import (
    EMBEDDED_CHUNKS_SCHEMA,
    DeltaTableConfig,
    create_embedded_chunks_table_sql,
    create_embedded_chunks_setup_sql,
    create_schema_sql,
    embedded_chunk_to_delta_row,
    embedded_chunks_to_delta_rows,
    enable_change_data_feed_sql,
    quote_identifier,
    sql_string,
)


def test_delta_table_config_builds_quoted_full_name():
    config = DeltaTableConfig(catalog="angloproject", schema="rag", table="embedded_chunks")

    assert config.full_name == "`angloproject`.`rag`.`embedded_chunks`"


def test_delta_table_config_rejects_invalid_identifiers():
    with pytest.raises(ValueError, match="schema"):
        DeltaTableConfig(catalog="angloproject", schema="bad-schema", table="embedded_chunks")


def test_create_table_sql_contains_schema_and_change_data_feed():
    sql = create_embedded_chunks_table_sql(DeltaTableConfig("angloproject", "rag", "embedded_chunks"))

    assert "CREATE TABLE IF NOT EXISTS `angloproject`.`rag`.`embedded_chunks`" in sql
    assert "`chunk_id` STRING" in sql
    assert "`embedding` ARRAY<DOUBLE>" in sql
    assert "'delta.enableChangeDataFeed' = 'true'" in sql


def test_create_schema_sql_creates_schema_if_missing():
    sql = create_schema_sql(DeltaTableConfig("angloproject", "rag", "embedded_chunks"))

    assert sql == "CREATE SCHEMA IF NOT EXISTS `angloproject`.`rag`"


def test_create_embedded_chunks_setup_sql_creates_schema_before_table():
    statements = create_embedded_chunks_setup_sql(DeltaTableConfig("angloproject", "rag", "embedded_chunks"))

    assert statements[0] == "CREATE SCHEMA IF NOT EXISTS `angloproject`.`rag`"
    assert statements[1].startswith("CREATE TABLE IF NOT EXISTS `angloproject`.`rag`.`embedded_chunks`")


def test_enable_change_data_feed_sql_targets_full_table_name():
    sql = enable_change_data_feed_sql(DeltaTableConfig("angloproject", "rag", "embedded_chunks"))

    assert sql.startswith("ALTER TABLE `angloproject`.`rag`.`embedded_chunks`")
    assert "'delta.enableChangeDataFeed' = 'true'" in sql


def test_embedded_chunk_to_delta_row_serializes_metadata():
    record = make_embedded_record()

    row = embedded_chunk_to_delta_row(record)

    assert row["chunk_id"] == record.chunk_id
    assert row["embedding"] == [0.1, 0.2]
    assert row["embedding_dimensions"] == 2
    assert row["metadata_json"] == '{"analyzer_id": "prebuilt-documentSearch", "source": "markdown"}'


def test_embedded_chunks_to_delta_rows_preserves_order():
    records = [make_embedded_record(chunk_index=0), make_embedded_record(chunk_index=1)]

    rows = embedded_chunks_to_delta_rows(records)

    assert [row["chunk_index"] for row in rows] == [0, 1]


def test_quote_identifier_and_sql_string_escape_values():
    assert quote_identifier("valid_name") == "`valid_name`"
    assert sql_string("Bob's comment") == "'Bob''s comment'"


def test_schema_contains_expected_primary_key_column_first():
    assert EMBEDDED_CHUNKS_SCHEMA[0][0] == "chunk_id"


def make_embedded_record(chunk_index: int = 0) -> EmbeddedChunkRecord:
    chunk = ChunkRecord.create(
        document_id="doc-1",
        chunk_index=chunk_index,
        content=f"Chunk {chunk_index}",
        content_type="text",
        source_url="https://example.test/reports/report.pdf",
        section_heading="Overview",
        metadata={"source": "markdown", "analyzer_id": "prebuilt-documentSearch"},
    )
    return EmbeddedChunkRecord.from_chunk(
        chunk=chunk,
        embedding=[0.1, 0.2],
        embedding_model="text-embedding-3-large",
        embedded_at="2026-06-07T00:00:00+00:00",
    )
