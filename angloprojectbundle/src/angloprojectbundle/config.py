from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration is missing."""


@dataclass(frozen=True)
class Settings:
    content_understanding_endpoint: str
    content_understanding_key: str
    blob_container_url: str
    output_dir: Path = Path("outputs")
    databricks_catalog: str = "angloprojectdatabricks"
    databricks_schema: str = "rag"
    embedded_chunks_table: str = "embedded_chunks"
    memory_table: str = "conversation_memory"
    vector_search_endpoint: str = "anglo_rag_vector_endpoint"
    vector_search_index: str = "embedded_chunks_index"


def get_settings(load_env_file: bool = True) -> Settings:
    if load_env_file:
        load_dotenv()

    return Settings(
        content_understanding_endpoint=_required_env("CONTENTUNDERSTANDING_ENDPOINT"),
        content_understanding_key=_required_env("CONTENTUNDERSTANDING_KEY"),
        blob_container_url=_required_env("BLOB_CONTAINER_URL"),
        output_dir=Path(os.environ.get("OUTPUT_DIR", "outputs")),
        databricks_catalog=os.environ.get("DATABRICKS_CATALOG", "angloprojectdatabricks"),
        databricks_schema=os.environ.get("DATABRICKS_SCHEMA", "rag"),
        embedded_chunks_table=os.environ.get("EMBEDDED_CHUNKS_TABLE", "embedded_chunks"),
        memory_table=os.environ.get("MEMORY_TABLE", "conversation_memory"),
        vector_search_endpoint=os.environ.get("VECTOR_SEARCH_ENDPOINT", "anglo_rag_vector_endpoint"),
        vector_search_index=os.environ.get("VECTOR_SEARCH_INDEX", "embedded_chunks_index"),
    )


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    raise ConfigurationError(f"Missing required environment variable: {name}")
