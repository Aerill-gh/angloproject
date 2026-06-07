from pathlib import Path

from angloprojectbundle.config import Settings
from angloprojectbundle.pipelines.databricks_setup import databricks_setup_sql, run_databricks_setup


def test_databricks_setup_sql_creates_schema_chunks_and_memory_tables():
    statements = databricks_setup_sql(make_settings())

    assert statements[0] == "CREATE SCHEMA IF NOT EXISTS `angloprojectdatabricks`.`rag`"
    assert statements[1].startswith(
        "CREATE TABLE IF NOT EXISTS `angloprojectdatabricks`.`rag`.`embedded_chunks`"
    )
    assert statements[2].startswith(
        "CREATE TABLE IF NOT EXISTS `angloprojectdatabricks`.`rag`.`conversation_memory`"
    )


def test_run_databricks_setup_executes_sql_in_order():
    spark = FakeSpark()
    statements = run_databricks_setup(spark_session=spark, settings=make_settings())

    assert spark.sql_calls == statements


class FakeSpark:
    def __init__(self) -> None:
        self.sql_calls: list[str] = []

    def sql(self, statement: str) -> None:
        self.sql_calls.append(statement)


def make_settings() -> Settings:
    return Settings(
        content_understanding_endpoint="https://example.services.ai.azure.com/",
        content_understanding_key="secret",
        blob_container_url="https://storage.blob.core.windows.net/docs",
        output_dir=Path("outputs"),
        databricks_catalog="angloprojectdatabricks",
        databricks_schema="rag",
        embedded_chunks_table="embedded_chunks",
        memory_table="conversation_memory",
        vector_search_endpoint="endpoint",
        vector_search_index="embedded_chunks_index",
    )
