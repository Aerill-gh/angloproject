from dataclasses import dataclass
from typing import Any, Protocol


ChatMessage = dict[str, str]


class ChatClient(Protocol):
    model: str

    def complete(self, messages: list[ChatMessage]) -> str:
        """Return a chat completion for the supplied messages."""


@dataclass(frozen=True)
class ChatConfig:
    azure_endpoint: str
    api_key: str
    deployment_name: str
    api_version: str
    temperature: float = 0.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        _require_non_empty("azure_endpoint", self.azure_endpoint)
        _require_non_empty("api_key", self.api_key)
        _require_non_empty("deployment_name", self.deployment_name)
        _require_non_empty("api_version", self.api_version)
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")


class AzureOpenAIChatClient:
    def __init__(self, config: ChatConfig, sdk_client: Any | None = None) -> None:
        self._config = config
        self._client = sdk_client or self._create_sdk_client(config)

    @property
    def model(self) -> str:
        return self._config.deployment_name

    def complete(self, messages: list[ChatMessage]) -> str:
        response = self._client.chat.completions.create(
            model=self._config.deployment_name,
            messages=messages,
            temperature=self._config.temperature,
        )
        content = response.choices[0].message.content
        return content or ""

    @staticmethod
    def _create_sdk_client(config: ChatConfig) -> Any:
        from openai import AzureOpenAI

        return AzureOpenAI(
            azure_endpoint=config.azure_endpoint,
            api_key=config.api_key,
            api_version=config.api_version,
            max_retries=config.max_retries,
        )


def _require_non_empty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"{name} is required")
