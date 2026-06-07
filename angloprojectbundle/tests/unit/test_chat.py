import pytest

from angloprojectbundle.integrations.chat import AzureOpenAIChatClient, ChatConfig


def test_azure_openai_chat_client_calls_sdk():
    sdk_client = FakeAzureOpenAIClient()
    client = AzureOpenAIChatClient(config=make_config(), sdk_client=sdk_client)

    answer = client.complete([{"role": "user", "content": "Hello"}])

    assert answer == "Hello back"
    assert client.model == "gpt-4o"
    assert sdk_client.requests == [
        {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.0,
        }
    ]


def test_chat_config_validates_required_fields():
    with pytest.raises(ValueError, match="deployment_name"):
        ChatConfig(
            azure_endpoint="https://example.openai.azure.com/",
            api_key="secret",
            deployment_name="",
            api_version="2024-02-01",
        )


class FakeMessage:
    content = "Hello back"


class FakeChoice:
    message = FakeMessage()


class FakeResponse:
    choices = [FakeChoice()]


class FakeCompletions:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def create(self, model: str, messages: list[dict[str, str]], temperature: float) -> FakeResponse:
        self.requests.append({"model": model, "messages": messages, "temperature": temperature})
        return FakeResponse()


class FakeChat:
    def __init__(self) -> None:
        self.completions = FakeCompletions()


class FakeAzureOpenAIClient:
    def __init__(self) -> None:
        self.chat = FakeChat()

    @property
    def requests(self) -> list[dict]:
        return self.chat.completions.requests


def make_config() -> ChatConfig:
    return ChatConfig(
        azure_endpoint="https://example.openai.azure.com/",
        api_key="secret",
        deployment_name="gpt-4o",
        api_version="2024-02-01",
    )
