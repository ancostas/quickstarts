import re
from pathlib import Path

import click
from langsmith import Client, agent_address, traceable, tracing_context
from ollama import Client as OllamaClient, Message
from pydantic import AnyHttpUrl, SecretStr, ValidationError
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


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
        # Keep the quickstart tied to its own endpoint and credentials.
        return (dotenv_settings,)


REFERENCE_NOTES = (
    "LangSmith records tool calls and model calls as nested spans.",
    "A model span records the messages sent to the model and the model response.",
    "A tool span records the tool input and the result it returns.",
)


@traceable(run_type="retriever")
def retrieve_notes(question: str) -> list[str]:
    terms = set(re.findall(r"\w+", question.lower()))
    return sorted(
        REFERENCE_NOTES,
        key=lambda note: len(terms.intersection(re.findall(r"\w+", note.lower()))),
        reverse=True,
    )[:2]


@traceable
def format_notes(notes: list[str]) -> str:
    return "\n".join(f"- {note}" for note in notes)


@traceable(run_type="tool")
def get_context(question: str) -> str:
    notes = retrieve_notes(question)
    return format_notes(notes)


@traceable(
    run_type="llm",
    process_inputs=lambda inputs: {"model": inputs["model"], "messages": inputs["messages"]},
)
def call_model(client: OllamaClient, model: str, messages: list[Message]) -> str:
    response = client.chat(model=model, messages=messages)
    return response.message.content or ""


@traceable(
    process_inputs=lambda inputs: {"question": inputs["question"], "turn_number": inputs["turn_number"]}
)
def turn(
    question: str,
    turn_number: int,
    history: list[Message],
    client: OllamaClient,
    model: str,
) -> str:
    context = get_context(question)
    return call_model(
        client,
        model,
        [
            Message(role="system", content=f"Answer using this context: {context}"),
            *history,
            Message(role="user", content=question),
        ],
    )


@traceable(process_inputs=lambda inputs: {"questions": inputs["questions"]})
def conversation(questions: tuple[str, ...], client: OllamaClient, model: str) -> list[str]:
    history: list[Message] = []
    answers = []
    for index, question in enumerate(questions, start=1):
        answer = turn(question, index, history, client, model)
        history.extend([Message(role="user", content=question), Message(role="assistant", content=answer)])
        answers.append(answer)
    return answers


@click.command()
@click.argument("questions", nargs=-1)
def main(questions: tuple[str, ...]) -> None:
    """Ask QUESTIONs in order and trace them as one conversation."""
    if not questions:
        questions = (
            "What does LangSmith record as nested spans?",
            "Of the two kinds you just named, which one captures a model response?",
        )

    try:
        settings = Settings()
    except ValidationError as exc:
        fields = ", ".join(str(error["loc"][0]).upper() for error in exc.errors(include_input=False))
        raise click.ClickException(f"Set valid values for {fields} in the quickstarts root .env.") from None

    address = (
        agent_address(settings.langsmith_agent_id, settings.langsmith_agent_environment)
        if settings.langsmith_agent_id
        else None
    )
    project = None if address else settings.langsmith_project
    smith = Client(
        api_url=str(settings.langsmith_endpoint),
        api_key=settings.langsmith_api_key.get_secret_value(),
    )
    client = OllamaClient(host="http://127.0.0.1:11434")
    with tracing_context(enabled=True, client=smith, address=address, project_name=project):
        try:
            answers = conversation(questions, client, settings.ollama_model)
            for index, (question, answer) in enumerate(zip(questions, answers), start=1):
                click.echo(f"Turn {index}: {question}\n{answer}\n")
        finally:
            smith.flush()


if __name__ == "__main__":
    main()
