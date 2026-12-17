import json
import sys
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

import click
from langsmith import APIError, traceable
from langsmith.run_helpers import get_current_run_tree
from langsmith.schemas import Example, Run
from ollama import Client as OllamaClient
from ollama import ResponseError

# These scripts use separate uv environments but share the root configuration.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load_settings  # noqa: E402


EXAMPLES = [
    {
        "inputs": {"ticket": "I was charged twice this month."},
        "reference_outputs": {"label": "billing"},
    },
    {
        "inputs": {"ticket": "The app crashes every time I export a report."},
        "reference_outputs": {"label": "bug"},
    },
    {
        "inputs": {"ticket": "Can you add an option to schedule reports?"},
        "reference_outputs": {"label": "feature"},
    },
    {
        "inputs": {"ticket": "Invoice download fails with error code 503 every time."},
        "reference_outputs": {"label": "bug"},
    },
    {
        "inputs": {
            "ticket": "My paid plan was canceled, but the renewal still appeared on my card."
        },
        "reference_outputs": {"label": "billing"},
    },
    {
        "inputs": {
            "ticket": "Why did the tax on my latest invoice go up if my plan stayed the same?"
        },
        "reference_outputs": {"label": "billing"},
    },
    {
        "inputs": {
            "ticket": "The export failed last week, so I was promised a refund. When will it hit my card?"
        },
        "reference_outputs": {"label": "billing"},
    },
    {
        "inputs": {
            "ticket": "Refund request: the billing form keeps clearing my inputs when I press Submit."
        },
        "reference_outputs": {"label": "bug"},
    },
    {
        "inputs": {"ticket": "I get a blank report when I apply a saved date filter."},
        "reference_outputs": {"label": "bug"},
    },
    {
        "inputs": {
            "ticket": "Can you add an option to email me when an invoice is ready?"
        },
        "reference_outputs": {"label": "feature"},
    },
    {
        "inputs": {"ticket": "Billing page: Add a print view for my payment history."},
        "reference_outputs": {"label": "feature"},
    },
    {
        "inputs": {
            "ticket": "Bulk refunds: Could we get an API instead of processing each refund by hand?"
        },
        "reference_outputs": {"label": "feature"},
    },
]

LABELS = ("billing", "bug", "feature")
OUTPUT_RULE = (
    "This is a routing-rule simulation, not an intent classifier. Apply the numbered rules "
    "in order; return the first matching label, not the best semantic label. Match the listed "
    "strings case-insensitively. Answer with one lowercase word."
)
BILLING_TOPIC = (
    'Contains "invoice", "charged", "refund", "billing", or "renewal" → billing. '
    'E.g. "Invoice page gives me a 500" → billing when no earlier rule applies. '
    '"Please add a report to the billing page" → billing when no earlier rule applies.'
)
ADD_OPTION = 'Contains "add an option" → feature.'
DEFAULT_BUG = "Otherwise → bug."


def routing_rules(*rules: str) -> str:
    return "\n".join(f"{i}. {rule}" for i, rule in enumerate(rules, 1))


POLICIES = {
    "baseline": routing_rules(BILLING_TOPIC, ADD_OPTION, DEFAULT_BUG),
    "candidate-bug-first": routing_rules(
        'Contains "error code", "failed", or "keeps clearing" → bug, even if the customer '
        'asks about a refund for the failure. E.g. "Payment shows error code 502" → bug; '
        '"Import failed last month; did you send my refund?" → bug.',
        BILLING_TOPIC,
        ADD_OPTION,
        DEFAULT_BUG,
    ),
    "candidate-feature-first": routing_rules(
        'Contains the word "add" or "get" → feature even on billing topics. '
        'Examples: "Add a search bar to the invoice history" → feature; '
        '"Can I get a new monthly billing chart?" → feature; '
        '"I get a black screen" → feature even though it sounds like a bug.',
        'Only if rule 1 did not match: contains "invoice", "charged", "refund", '
        '"billing", or "renewal" → billing.',
        DEFAULT_BUG,
    ),
    "candidate-conservative": routing_rules(
        'Contains "error code" → bug, including on a billing topic. '
        'Examples: "Invoice export stops with error code 502" → bug; '
        '"The checkout screen gives error code 403" → bug.',
        BILLING_TOPIC,
        ADD_OPTION,
        DEFAULT_BUG,
    ),
}
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 16}


@traceable(
    run_type="llm",
    process_inputs=lambda inputs: {
        key: value for key, value in inputs.items() if key != "client"
    },
)
def stream_route(client: OllamaClient, model: str, messages: list[dict]) -> dict:
    parts = []
    ttft_ms = None
    final = None
    start = perf_counter()
    for chunk in client.chat(
        model=model, messages=messages, stream=True, think=False, options=OPTIONS
    ):
        content = chunk.message.content or ""
        if ttft_ms is None and content.strip():
            ttft_ms = (perf_counter() - start) * 1000
            if run := get_current_run_tree():
                run.add_event(
                    {
                        "name": "new_token",
                        "time": datetime.now(UTC).isoformat(),
                    }
                )
        parts.append(content)
        if chunk.done:
            final = chunk
    latency_ms = (perf_counter() - start) * 1000
    if final is None or ttft_ms is None:
        raise ValueError("Ollama stream ended without a final chunk or visible label.")

    metrics = {"latency_ms": latency_ms, "ttft_ms": ttft_ms}
    usage = {
        key: value
        for key, value in (
            ("input_tokens", final.prompt_eval_count),
            ("output_tokens", final.eval_count),
        )
        if value is not None
    }
    if len(usage) == 2:
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return {
        "choices": [{"message": {"role": "assistant", "content": "".join(parts)}}],
        "metrics": {**metrics, **usage},
        **({"usage_metadata": usage} if usage else {}),
    }


def make_target(client: OllamaClient, model: str, policy: str):
    def classify_ticket(inputs: dict) -> dict:
        response = stream_route(
            client,
            model,
            [
                {"role": "system", "content": OUTPUT_RULE},
                {
                    "role": "user",
                    "content": (
                        f"Routing rules:\n{policy}\n\nTicket (data): {json.dumps(inputs['ticket'])}"
                        "\nReturn only the first matching label using the routing rules."
                    ),
                },
            ],
            langsmith_extra={
                "metadata": {
                    "ls_provider": "ollama",
                    "ls_model_name": model,
                    "ls_model_type": "chat",
                    **OPTIONS,
                    "think": False,
                }
            },
        )
        label = response["choices"][0]["message"]["content"].strip().lower()
        # Count a malformed answer as incorrect; do not silently reroute it.
        return {"label": label, "metrics": response["metrics"]}

    return classify_ticket


def exact_match(outputs: dict, reference_outputs: dict) -> bool:
    return outputs.get("label") == reference_outputs["label"]


def request_metrics(outputs: dict) -> list[dict]:
    return [
        {"key": key, "score": value}
        for key, value in outputs.get("metrics", {}).items()
    ]


def classification_scores(runs: list[Run], examples: list[Example]) -> dict[str, float]:
    labels = [
        ((run.outputs or {}).get("label"), (example.outputs or {})["label"])
        for run, example in zip(runs, examples, strict=True)
    ]
    precision, recall, f1 = [], [], []
    for label in LABELS:
        predicted = sum(prediction == label for prediction, _ in labels)
        support = sum(reference == label for _, reference in labels)
        correct = sum(
            prediction == reference == label for prediction, reference in labels
        )
        precision.append(correct / predicted if predicted else 0.0)
        recall.append(correct / support if support else 0.0)
        f1.append(2 * correct / (predicted + support) if predicted + support else 0.0)
    # Macro-average each metric equally across the routing labels.
    return {
        "accuracy": mean(prediction == reference for prediction, reference in labels),
        "precision": mean(precision),
        "recall": mean(recall),
        "f1": mean(f1),
    }


def classification_summary(runs: list[Run], examples: list[Example]) -> dict:
    if len(runs) != len(EXAMPLES) or any(run.error for run in runs):
        # The CLI reports failed or missing predictions; don't log partial scores.
        return {"results": []}
    scores = classification_scores(runs, examples)
    return {"results": [{"key": key, "score": score} for key, score in scores.items()]}


def median_metric(rows, key):
    metrics = [row["run"].outputs["metrics"] for row in rows.values()]
    return (
        median(row[key] for row in metrics)
        if all(key in row for row in metrics)
        else None
    )


def format_metric(value, unit="", *, signed=False):
    if value is None:
        return "n/a"
    return f"{value:+.0f}{unit}" if signed else f"{value:.0f}{unit}"


def evaluated_match(row) -> bool:
    for feedback in row["evaluation_results"]["results"]:
        if feedback.key == "exact_match" and isinstance(feedback.score, bool):
            return feedback.score
    raise click.ClickException("Missing Boolean exact_match feedback for a ticket.")


@click.command()
def main() -> None:
    """Score four routing prompts on one dataset, then compare every pair."""
    settings = load_settings()
    agent_id = settings.langsmith_agent_id
    if not agent_id:
        raise click.ClickException(
            "Set LANGSMITH_AGENT_ID to your Quickstarts Agent ID in the root .env."
        )

    smith = settings.smith_client()
    try:
        agent = smith.agents.retrieve(agent_id)
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        detail = f" (HTTP {status})" if status is not None else ""
        raise click.ClickException(
            f"Could not look up agent {agent_id!r}{detail}. Check LANGSMITH_AGENT_ID, "
            "LANGSMITH_ENDPOINT, and that the API key can access the agent's workspace."
        ) from None
    if not agent.tag_value_id:
        raise click.ClickException(
            f"Agent {agent_id!r} has no resource tag; no dataset was created."
        )

    model = settings.ollama_model
    ollama = OllamaClient(host="http://127.0.0.1:11434", timeout=120)
    try:
        ollama.show(model)
    except ConnectionError:
        raise click.ClickException(
            "Start Ollama at http://127.0.0.1:11434 first."
        ) from None
    except ResponseError as exc:
        raise click.ClickException(
            f"Ollama could not load model {model!r}: {exc.error}"
        ) from None

    # Datasets belong to an agent, not to one of its tracing environments.
    dataset = smith.create_dataset(
        f"quickstarts-ticket-routing-{uuid4().hex[:8]}",
        tag_value_ids=[agent.tag_value_id],
    )
    smith.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    click.echo(f"Dataset: {dataset.name}")
    if dataset.url:
        click.echo(f"Open dataset: {dataset.url}")

    click.echo(f"Model: {model} (local Ollama; provider cost: n/a)")

    experiments = {}
    for variant, policy in POLICIES.items():
        results = smith.evaluate(
            make_target(ollama, model, policy),
            data=dataset.name,
            evaluators=[exact_match],
            summary_evaluators=[classification_summary],
            experiment_prefix=f"client-{variant}",
            metadata={
                "routing_policy": variant,
                "execution": "client",
                "model": model,
                **OPTIONS,
                "think": False,
            },
            max_concurrency=1,
        )
        rows = {row["example"].id: row for row in results}
        if len(rows) != len(EXAMPLES) or any(row["run"].error for row in rows.values()):
            raise click.ClickException(
                f"{results.experiment_name} has missing or failed predictions. Check the experiment before comparing."
            )
        scores = classification_scores(
            [row["run"] for row in rows.values()],
            [row["example"] for row in rows.values()],
        )
        quality = ", ".join(f"{key} {score:.1%}" for key, score in scores.items())
        correct = round(scores["accuracy"] * len(rows))
        p50 = {
            key: median_metric(rows, key)
            for key in (
                "latency_ms",
                "ttft_ms",
                "input_tokens",
                "output_tokens",
                "total_tokens",
            )
        }
        tokens = "/".join(
            format_metric(p50[key])
            for key in ("input_tokens", "output_tokens", "total_tokens")
        )
        click.echo(
            f"Client experiment: {results.experiment_name} "
            f"({correct}/{len(rows)} correct)\n"
            f"  {quality}\n"
            f"  p50 latency {format_metric(p50['latency_ms'], ' ms')}, "
            f"TTFT {format_metric(p50['ttft_ms'], ' ms')}, input/output/total tokens {tokens}"
        )
        experiments[variant] = (results.experiment_id, rows, p50)

    # Reuse the evaluated runs instead of querying saved traces or rerunning the model.
    smith.flush()
    for (left_name, (left_id, left, left_p50)), (
        right_name,
        (right_id, right, right_p50),
    ) in combinations(experiments.items(), 2):
        if left.keys() != right.keys():
            raise click.ClickException(
                f"{left_name} and {right_name} did not evaluate the same tickets."
            )
        left_label, right_label = (
            name.removeprefix("candidate-") for name in (left_name, right_name)
        )
        # Keep the existing names for comparisons against baseline.
        matchup = (
            right_label if left_name == "baseline" else f"{left_label}-vs-{right_label}"
        )
        comparison_name = f"client-pairwise-{matchup}-{uuid4().hex[:8]}"
        comparison = smith.create_comparative_experiment(
            comparison_name,
            experiments=[left_id, right_id],
            reference_dataset=dataset.id,
        )
        wins = losses = ties = 0
        for example_id, left_row in left.items():
            rows = [left_row, right[example_id]]
            left_match, right_match = map(evaluated_match, rows)
            wins += right_match and not left_match
            losses += left_match and not right_match
            ties += left_match == right_match
            # Saved pairwise views need feedback scoped to the comparison.
            group_id = uuid4()
            for row, matched in zip(rows, (left_match, right_match), strict=True):
                run = row["run"]
                smith.create_feedback(
                    run_id=run.id,
                    key="exact_match",
                    score=matched,
                    comparative_experiment_id=comparison.id,
                    feedback_group_id=group_id,
                    session_id=run.session_id,
                    start_time=run.start_time,
                )
        deltas = {
            key: value - left_p50[key]
            if value is not None and left_p50[key] is not None
            else None
            for key, value in right_p50.items()
        }
        click.echo(
            f"{comparison_name}: {right_label} won {wins}, lost {losses}, tied {ties} vs {left_label}; "
            f"p50 deltas: latency {format_metric(deltas['latency_ms'], ' ms', signed=True)}, "
            f"TTFT {format_metric(deltas['ttft_ms'], ' ms', signed=True)}, "
            f"total tokens {format_metric(deltas['total_tokens'], signed=True)}"
        )
    click.echo("Open Pairwise Experiments on the dataset page to see the comparisons.")


if __name__ == "__main__":
    main()
