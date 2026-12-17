import re
import sys
from pathlib import Path

import click
from langsmith import traceable, tracing_context
from ollama import Client as OllamaClient, Message

# These scripts use separate uv environments but share the root configuration.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load_settings  # noqa: E402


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
    process_inputs=lambda inputs: {
        "model": inputs["model"],
        "messages": inputs["messages"],
    },
)
def call_model(client: OllamaClient, model: str, messages: list[Message]) -> str:
    response = client.chat(model=model, messages=messages)
    return response.message.content or ""


@traceable(
    process_inputs=lambda inputs: {
        "question": inputs["question"],
        "turn_number": inputs["turn_number"],
    }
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
def conversation(
    questions: tuple[str, ...], client: OllamaClient, model: str
) -> list[str]:
    history: list[Message] = []
    answers = []
    for index, question in enumerate(questions, start=1):
        answer = turn(question, index, history, client, model)
        history.extend(
            [
                Message(role="user", content=question),
                Message(role="assistant", content=answer),
            ]
        )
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

    settings = load_settings()
    address = settings.trace_address()
    project = None if address else settings.langsmith_project
    smith = settings.smith_client()
    client = OllamaClient(host="http://127.0.0.1:11434")
    with tracing_context(
        enabled=True, client=smith, address=address, project_name=project
    ):
        try:
            answers = conversation(questions, client, settings.ollama_model)
            for index, (question, answer) in enumerate(
                zip(questions, answers), start=1
            ):
                click.echo(f"Turn {index}: {question}\n{answer}\n")
        finally:
            smith.flush()


if __name__ == "__main__":
    main()
