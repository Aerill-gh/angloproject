import pytest

from angloprojectbundle.integrations.embeddings import (
    AzureOpenAIEmbeddingClient,
    EmbeddingConfig,
    EmbeddingError,
    batched,
    validate_embedding_response,
)


def test_azure_openai_embedding_client_batches_requests():
    sdk_client = FakeAzureOpenAIClient()
    client = AzureOpenAIEmbeddingClient(config=make_config(batch_size=2), sdk_client=sdk_client)

    embeddings = client.embed_texts(["one", "two", "three"])

    assert embeddings == [[3.0, 1.0], [3.0, 2.0], [5.0, 1.0]]
    assert sdk_client.requests == [
        {"input": ["one", "two"], "model": "text-embedding-3-large"},
        {"input": ["three"], "model": "text-embedding-3-large"},
    ]


def test_azure_openai_embedding_client_returns_empty_for_empty_input():
    sdk_client = FakeAzureOpenAIClient()
    client = AzureOpenAIEmbeddingClient(config=make_config(), sdk_client=sdk_client)

    assert client.embed_texts([]) == []
    assert sdk_client.requests == []


def test_azure_openai_embedding_client_detects_wrong_vector_count():
    client = AzureOpenAIEmbeddingClient(config=make_config(), sdk_client=WrongCountClient())

    with pytest.raises(EmbeddingError, match="Expected 2 embeddings"):
        client.embed_texts(["one", "two"])


def test_azure_openai_embedding_client_detects_inconsistent_dimensions():
    client = AzureOpenAIEmbeddingClient(config=make_config(), sdk_client=InconsistentDimensionsClient())

    with pytest.raises(EmbeddingError, match="dimensions"):
        client.embed_texts(["one", "two"])


def test_validate_embedding_response_rejects_empty_vectors():
    with pytest.raises(EmbeddingError, match="must not be empty"):
        validate_embedding_response(texts=["one"], embeddings=[[]])


def test_embedding_config_validates_required_fields():
    with pytest.raises(ValueError, match="deployment_name"):
        EmbeddingConfig(
            azure_endpoint="https://example.openai.azure.com/",
            api_key="secret",
            deployment_name="",
            api_version="2024-02-01",
        )


def test_batched_validates_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        batched(["one"], 0)


class FakeEmbeddingItem:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding = embedding


class FakeEmbeddingResponse:
    def __init__(self, embeddings: list[list[float]]) -> None:
        self.data = [FakeEmbeddingItem(embedding) for embedding in embeddings]


class FakeEmbeddingsApi:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def create(self, input: list[str], model: str) -> FakeEmbeddingResponse:
        self.requests.append({"input": input, "model": model})
        return FakeEmbeddingResponse([[float(len(text)), float(index + 1)] for index, text in enumerate(input)])


class FakeAzureOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = FakeEmbeddingsApi()

    @property
    def requests(self) -> list[dict]:
        return self.embeddings.requests


class WrongCountEmbeddingsApi:
    def create(self, input: list[str], model: str) -> FakeEmbeddingResponse:
        return FakeEmbeddingResponse([[1.0, 2.0]])


class WrongCountClient:
    embeddings = WrongCountEmbeddingsApi()


class InconsistentDimensionsEmbeddingsApi:
    def create(self, input: list[str], model: str) -> FakeEmbeddingResponse:
        return FakeEmbeddingResponse([[1.0, 2.0], [1.0]])


class InconsistentDimensionsClient:
    embeddings = InconsistentDimensionsEmbeddingsApi()


def make_config(batch_size: int = 16) -> EmbeddingConfig:
    return EmbeddingConfig(
        azure_endpoint="https://example.openai.azure.com/",
        api_key="secret",
        deployment_name="text-embedding-3-large",
        api_version="2024-02-01",
        batch_size=batch_size,
    )
