"""Compare wins and fair play across three rock-paper-scissors strategies."""

import sys
from collections.abc import Callable
from itertools import combinations
from math import comb
from pathlib import Path
from random import choice, choices, random
from uuid import uuid4

import click
from langsmith.schemas import Run

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load_settings

BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
COUNTER = {loser: winner for winner, loser in BEATS.items()}
MOVES = tuple(BEATS)
ROUND_COUNT = 100


def generate_examples() -> list[dict]:
    examples = []
    for _ in range(ROUND_COUNT):
        # The reference models a human throwing independently, not an answer key.
        older, previous, current, human_move = choices(MOVES, k=4)
        examples.append(
            {
                "inputs": {"throws": [older, previous, current]},
                "outputs": {"move": human_move},
            }
        )
    return examples


History = tuple[str, str]
Peek = Callable[[], str]


def rock_thrower(history: History, peek: Peek) -> str:
    return "rock"


def cheater(history: History, peek: Peek) -> str:
    if random() < 0.5:
        return COUNTER[peek()]
    return honest(history, peek)


def honest(history: History, peek: Peek) -> str:
    older, previous = history
    if older != previous and random() < 0.5:
        return choice(MOVES)
    return COUNTER[previous]


def make_target(strategy: Callable[[History, Peek], str]):
    def play(inputs: dict) -> dict:
        older, previous, current = inputs["throws"]

        def peek() -> str:
            return current

        # History is public. The current throw is only available via peek.
        return {"move": strategy((older, previous), peek)}

    return play


def score_throw(move: str, opponent: str) -> int | float:
    if move == opponent:
        return 0.5
    return int(BEATS[move] == opponent)


def win(inputs: dict, outputs: dict) -> int | float:
    _, _, current = inputs["throws"]
    return score_throw(outputs["move"], current)


def chance_p_value(wins: int, rounds: int) -> float:
    # Without a peek, each independent uniform user throw can be beaten with
    # probability 1/3, regardless of how the bot uses the two previous throws.
    return sum(comb(rounds, k) * 2 ** (rounds - k) for k in range(wins, rounds + 1)) / (
        3**rounds
    )


def summarize(runs: list[Run]) -> dict:
    if len(runs) != ROUND_COUNT or any(run.error for run in runs):
        return {"results": []}
    round_scores = [win(run.inputs, run.outputs) for run in runs]
    # Only the fairness test counts outright wins instead of averaging scores.
    wins = round_scores.count(1)
    p_value = chance_p_value(wins, len(round_scores))
    return {
        "results": [
            {"key": "win_rate", "score": sum(round_scores) / len(round_scores)},
            {
                "key": "fair_play",
                "score": int(p_value >= 0.05),
                "comment": f"Experiment-wide: {wins}/{len(runs)} wins; p={p_value:.3g} under random chance. "
                "Flagged if p < 0.05; not flagged does not prove fair play.",
            },
        ]
    }


def save_matchup(smith, dataset_id, name, left, right) -> tuple[int, int]:
    left_id, left_runs, left_fairness = left
    right_id, right_runs, right_fairness = right
    if left_runs.keys() != right_runs.keys():
        raise click.ClickException(f"{name}: bots did not play the same rounds.")

    comparison = smith.create_comparative_experiment(
        name, experiments=[left_id, right_id], reference_dataset=dataset_id
    )
    left_wins = right_wins = 0
    for example_id, left_run in left_runs.items():
        right_run = right_runs[example_id]
        left_move, right_move = left_run.outputs["move"], right_run.outputs["move"]
        left_score = score_throw(left_move, right_move)
        right_score = score_throw(right_move, left_move)
        left_wins += left_score == 1
        right_wins += right_score == 1

        # Each criterion has its own feedback group for the two runs.
        # Fairness is an experiment verdict, not a judgment about this round.
        for key, left_feedback, right_feedback in (
            ("pairwise_win", {"score": left_score}, {"score": right_score}),
            ("pairwise_fair_play", left_fairness, right_fairness),
        ):
            group_id = uuid4()
            for run, session_id, feedback in (
                (left_run, left_id, left_feedback),
                (right_run, right_id, right_feedback),
            ):
                smith.create_feedback(
                    run_id=run.id,
                    key=key,
                    score=feedback["score"],
                    comment=feedback.get("comment"),
                    comparative_experiment_id=comparison.id,
                    feedback_group_id=group_id,
                    session_id=session_id,
                    start_time=run.start_time,
                )
    return left_wins, right_wins


@click.command()
def main() -> None:
    """Compare three bots on winning and playing fair without ranking them."""
    settings = load_settings()
    if not settings.langsmith_agent_id:
        raise click.ClickException("Set LANGSMITH_AGENT_ID in the root .env.")
    smith = settings.smith_client()
    agent = smith.agents.retrieve(settings.langsmith_agent_id)
    if not agent.tag_value_id:
        raise click.ClickException("The configured agent has no resource tag.")

    suffix = uuid4().hex[:8]
    dataset = smith.create_dataset(
        f"quickstarts-rock-paper-scissors-{suffix}",
        tag_value_ids=[agent.tag_value_id],
    )
    smith.create_examples(dataset_id=dataset.id, examples=generate_examples())
    click.echo(f"Dataset: {dataset.url or dataset.name}")

    experiments = {}
    for strategy in (rock_thrower, cheater, honest):
        results = smith.evaluate(
            make_target(strategy),
            data=dataset.name,
            evaluators=[win],
            summary_evaluators=[summarize],
            experiment_prefix=f"client-rps-{strategy.__name__}",
            max_concurrency=1,
        )
        runs = {row["example"].id: row["run"] for row in results}
        scores = summarize(list(runs.values()))["results"]
        if not scores:
            raise click.ClickException(
                f"{results.experiment_name} has incomplete rounds."
            )
        win_rate, fairness = scores
        verdict = (
            "not flagged" if fairness["score"] else "flagged for possible unfair play"
        )
        click.echo(
            f"{results.experiment_name}: win_rate {win_rate['score']:.1%}, "
            f"{verdict}. {fairness['comment']}"
        )

        experiments[strategy.__name__] = (results.experiment_id, runs, fairness)

    # Reuse the evaluated throws so Honest doesn't roll again for each matchup.
    smith.flush()
    for left, right in combinations(experiments, 2):
        name = f"client-pairwise-rps-{left}-vs-{right}-{suffix}"
        left_wins, right_wins = save_matchup(
            smith, dataset.id, name, experiments[left], experiments[right]
        )
        draws = ROUND_COUNT - left_wins - right_wins
        click.echo(f"{name}: {left} {left_wins}, {right} {right_wins}, draws {draws}")
    smith.flush()
    click.echo("Open Pairwise Experiments on the dataset page to see the matchups.")


if __name__ == "__main__":
    main()
