import logging
from typing import Any

from angloprojectbundle.config import Settings
from angloprojectbundle.integrations.databricks_delta import (
    DeltaTableConfig,
    create_embedded_chunks_table_sql,
    create_schema_sql,
)
from angloprojectbundle.integrations.memory import create_memory_table_sql

logger = logging.getLogger(__name__)


def embedded_chunks_table_config(settings: Settings) -> DeltaTableConfig:
    return DeltaTableConfig(
        catalog=settings.databricks_catalog,
        schema=settings.databricks_schema,
        table=settings.embedded_chunks_table,
    )


def memory_table_config(settings: Settings) -> DeltaTableConfig:
    return DeltaTableConfig(
        catalog=settings.databricks_catalog,
        schema=settings.databricks_schema,
        table=settings.memory_table,
    )


def databricks_setup_sql(settings: Settings) -> list[str]:
    embedded_chunks = embedded_chunks_table_config(settings)
    memory = memory_table_config(settings)
    return [
        create_schema_sql(embedded_chunks),
        create_embedded_chunks_table_sql(embedded_chunks),
        create_memory_table_sql(memory),
    ]


def run_databricks_setup(spark_session: Any, settings: Settings) -> list[str]:
    statements = databricks_setup_sql(settings)
    for statement in statements:
        logger.info("Running Databricks setup SQL statement")
        spark_session.sql(statement)
    return statements
