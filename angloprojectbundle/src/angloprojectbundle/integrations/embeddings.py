from dataclasses import dataclass
from typing import Any, Protocol


class EmbeddingError(RuntimeError):
    """Raised when an embedding response is invalid."""


class EmbeddingClient(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector for each input text."""


@dataclass(frozen=True)
class EmbeddingConfig:
    azure_endpoint: str
    api_key: str
    deployment_name: str
    api_version: str
    batch_size: int = 16
    max_retries: int = 2

    def __post_init__(self) -> None:
        _require_non_empty("azure_endpoint", self.azure_endpoint)
        _require_non_empty("api_key", self.api_key)
        _require_non_empty("deployment_name", self.deployment_name)
        _require_non_empty("api_version", self.api_version)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")


class AzureOpenAIEmbeddingClient:
    def __init__(self, config: EmbeddingConfig, sdk_client: Any | None = None) -> None:
        self._config = config
        self._client = sdk_client or self._create_sdk_client(config)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for batch in batched(texts, self._config.batch_size):
            embeddings.extend(self._embed_batch(batch))

        validate_embedding_response(texts=texts, embeddings=embeddings)
        return embeddings

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            input=texts,
            model=self._config.deployment_name,
        )
        embeddings = [_extract_embedding(item) for item in response.data]
        validate_embedding_response(texts=texts, embeddings=embeddings)
        return embeddings

    @staticmethod
    def _create_sdk_client(config: EmbeddingConfig) -> Any:
        from openai import AzureOpenAI

        return AzureOpenAI(
            azure_endpoint=config.azure_endpoint,
            api_key=config.api_key,
            api_version=config.api_version,
            max_retries=config.max_retries,
        )


def validate_embedding_response(texts: list[str], embeddings: list[list[float]]) -> None:
    if len(embeddings) != len(texts):
        raise EmbeddingError(f"Expected {len(texts)} embeddings, received {len(embeddings)}")

    if not embeddings:
        return

    dimensions = len(embeddings[0])
    if dimensions == 0:
        raise EmbeddingError("Embedding vectors must not be empty")

    for embedding in embeddings:
        if len(embedding) != dimensions:
            raise EmbeddingError("Embedding dimensions are inconsistent")


def batched(items: list[str], batch_size: int) -> list[list[str]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def _extract_embedding(item: Any) -> list[float]:
    embedding = item.get("embedding") if isinstance(item, dict) else getattr(item, "embedding", None)
    if not isinstance(embedding, list):
        raise EmbeddingError("Embedding response item is missing an embedding vector")
    return [float(value) for value in embedding]


def _require_non_empty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"{name} is required")
