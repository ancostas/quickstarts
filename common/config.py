from pathlib import Path

import click
from langsmith import Client, agent_address
from pydantic import AnyHttpUrl, SecretStr, ValidationError
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    ollama_model: str = "qwen3.5:9b"
    langsmith_endpoint: AnyHttpUrl
    langsmith_api_key: SecretStr
    langsmith_web_url: AnyHttpUrl | None = None
    langsmith_project: str = "quickstarts"
    langsmith_agent_id: str | None = None
    langsmith_agent_environment: str = "local"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Don't let ambient shell settings override the local endpoint or agent.
        return (dotenv_settings,)

    def trace_address(self):
        if self.langsmith_agent_id:
            return agent_address(
                self.langsmith_agent_id, self.langsmith_agent_environment
            )
        return None

    def smith_client(self) -> Client:
        web_url = self.langsmith_web_url
        if web_url is None and self.langsmith_endpoint.host in {
            "localhost",
            "127.0.0.1",
            "[::1]",
        }:
            web_url = "http://localhost:3000"
        return Client(
            api_url=str(self.langsmith_endpoint),
            api_key=self.langsmith_api_key.get_secret_value(),
            web_url=str(web_url).rstrip("/") if web_url else None,
        )


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        fields = ", ".join(
            str(error["loc"][0]).upper() for error in exc.errors(include_input=False)
        )
        raise click.ClickException(
            f"Set valid values for {fields} in the quickstarts root .env."
        ) from None
