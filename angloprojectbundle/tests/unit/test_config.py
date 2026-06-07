from pathlib import Path

import pytest

from angloprojectbundle.config import ConfigurationError, get_settings


def test_get_settings_reads_required_environment(monkeypatch):
    monkeypatch.setenv("CONTENTUNDERSTANDING_ENDPOINT", "https://example.services.ai.azure.com/")
    monkeypatch.setenv("CONTENTUNDERSTANDING_KEY", "secret")
    monkeypatch.setenv("BLOB_CONTAINER_URL", "https://storage.blob.core.windows.net/docs")
    monkeypatch.setenv("OUTPUT_DIR", "custom_outputs")

    settings = get_settings(load_env_file=False)

    assert settings.content_understanding_endpoint == "https://example.services.ai.azure.com/"
    assert settings.content_understanding_key == "secret"
    assert settings.blob_container_url == "https://storage.blob.core.windows.net/docs"
    assert settings.output_dir == Path("custom_outputs")
    assert settings.databricks_catalog == "angloprojectdatabricks"
    assert settings.databricks_schema == "rag"
    assert settings.embedded_chunks_table == "embedded_chunks"
    assert settings.memory_table == "conversation_memory"
    assert settings.vector_search_endpoint == "anglo_rag_vector_endpoint"
    assert settings.vector_search_index == "embedded_chunks_index"


def test_get_settings_reads_optional_databricks_environment(monkeypatch):
    monkeypatch.setenv("CONTENTUNDERSTANDING_ENDPOINT", "https://example.services.ai.azure.com/")
    monkeypatch.setenv("CONTENTUNDERSTANDING_KEY", "secret")
    monkeypatch.setenv("BLOB_CONTAINER_URL", "https://storage.blob.core.windows.net/docs")
    monkeypatch.setenv("DATABRICKS_CATALOG", "custom_catalog")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "custom_schema")
    monkeypatch.setenv("EMBEDDED_CHUNKS_TABLE", "custom_chunks")
    monkeypatch.setenv("MEMORY_TABLE", "custom_memory")
    monkeypatch.setenv("VECTOR_SEARCH_ENDPOINT", "5b43f5fc-88ce-44ba-a650-c8c9858fdd62")
    monkeypatch.setenv("VECTOR_SEARCH_INDEX", "custom_chunks_index")

    settings = get_settings(load_env_file=False)

    assert settings.databricks_catalog == "custom_catalog"
    assert settings.databricks_schema == "custom_schema"
    assert settings.embedded_chunks_table == "custom_chunks"
    assert settings.memory_table == "custom_memory"
    assert settings.vector_search_endpoint == "5b43f5fc-88ce-44ba-a650-c8c9858fdd62"
    assert settings.vector_search_index == "custom_chunks_index"


def test_get_settings_raises_clear_error_for_missing_required_environment(monkeypatch):
    monkeypatch.delenv("CONTENTUNDERSTANDING_ENDPOINT", raising=False)
    monkeypatch.setenv("CONTENTUNDERSTANDING_KEY", "secret")
    monkeypatch.setenv("BLOB_CONTAINER_URL", "https://storage.blob.core.windows.net/docs")

    with pytest.raises(ConfigurationError, match="CONTENTUNDERSTANDING_ENDPOINT"):
        get_settings(load_env_file=False)
