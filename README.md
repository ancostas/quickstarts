# LangSmith onboarding quickstarts

## 1. Start LangSmith locally

Follow the [LangSmith local Quick Start](https://github.com/langchain-ai/langchainplus/blob/main/README.md#quick-start), including its [prerequisites](https://github.com/langchain-ai/langchainplus/blob/main/README.md#prerequisites). Once the stack is running, sign in to the [local LangSmith UI](http://localhost:3000) and use an API key from that instance. If you configured randomized ports, check `.env.ports.override` in that checkout for `LANGSMITH_URL` and `NGINX_HOST_PORT`.

## 2. Set up Ollama on macOS

Install and start Ollama with Homebrew:

```sh
brew install ollama
brew services start ollama
```

Once Ollama is running, paste this to check the server, download the model, and try a local prompt:

```sh
curl -fsS http://127.0.0.1:11434/api/version &&
  ollama pull qwen3.5:9b &&
  ollama run qwen3.5:9b "Reply in one short sentence: What is a trace?"
```

If the first command reports a connection error, check `brew services list` and run `brew services start ollama` if the service is not running. Wait for the server to start, then rerun the block. Ollama runs on your Mac and does not need an OpenAI or Anthropic key.

Optional: with a recent Ollama version, download Qwen4 with `ollama pull qwen4:35b-a3b` and set `OLLAMA_MODEL=qwen4:35b-a3b` in the root `.env`. The 9B model is the default because it is a smaller download and needs less memory.

## 3. Configure the shared `.env`

In your local LangSmith UI, open the existing **Quickstarts** agent or [create it](https://docs.langchain.com/langsmith/create-an-agent#name-an-agent-traced-from-outside-langsmith). Copy its **Agent ID**, not its display name. Then edit the Git-ignored `~/quickstarts/.env`:

```dotenv
LANGSMITH_ENDPOINT=http://localhost:1980/api/v1
LANGSMITH_API_KEY=<your-local-langsmith-api-key>
LANGSMITH_AGENT_ID=<your-agent-id>
LANGSMITH_AGENT_ENVIRONMENT=local
```

Replace the placeholders. If `LANGSMITH_API_KEY` already contains a key issued by your local instance, keep it. Remove `LANGSMITH_PROJECT` if you added it from an earlier version of this example. For randomized ports, replace `1980` with `NGINX_HOST_PORT` from the LangSmith checkout’s `.env.ports.override`.

Both quickstarts load this file through `common/config.py`; there’s nothing to export or source. Tracing is always on, so don’t add `LANGSMITH_TRACING`. Ollama defaults to `qwen3.5:9b` unless you set `OLLAMA_MODEL`. For inference without tracing, use the Ollama smoke test above.

## Quickstarts

All commands below assume you’re already at the quickstarts repository root.

### Tracing

These examples use [mise](https://mise.jdx.dev/getting-started.html) to run a pinned version of uv. No default uv version is needed.

```sh
mise x uv@0.13.4 -- uv run --locked --project langsmith-tracing-quickstart langsmith-tracing-quickstart/app.py
```

`--project` tells uv which example’s lockfile and virtual environment to use. There’s nothing to activate.

The example uses Ollama’s native Python client to call `http://127.0.0.1:11434`. It does not use the OpenAI SDK.

The default run asks two questions. The second turn gets the first question and answer as conversation history. To use your own prompts, pass one quoted argument per turn:

```sh
mise x uv@0.13.4 -- uv run --locked --project langsmith-tracing-quickstart langsmith-tracing-quickstart/app.py "What does LangSmith trace?" "Give me an example of one of those spans."
```

One argument runs one turn; each invocation starts a fresh conversation. In your agent’s **Local** environment, open the `conversation` trace and expand either turn and its `get_context` tool span:

```text
conversation
└── turn (one per question)
    ├── get_context (tool)
    │   ├── retrieve_notes (retriever)
    │   └── format_notes (chain)
    └── call_model (LLM)
```

The retriever ranks a small set of built-in notes; the formatter turns the selected notes into context for the model. Neither requires another service. See the [official tracing quickstart](https://docs.langchain.com/langsmith/observability-quickstart).

### Evaluation

Run [the Python example](langsmith-evaluation-quickstart/app.py) to compare a baseline prompt and three candidates on the same 12 support tickets. All four use the same harness and stream real responses from your local Ollama model. Start Ollama and pull the model in section 2 first; there’s nothing to configure in the LangSmith UI beyond the agent and key in section 3.

From the quickstarts root, run:

```sh
mise x uv@0.13.4 -- uv run --locked --project langsmith-evaluation-quickstart langsmith-evaluation-quickstart/app.py
```

The script creates a fresh dataset linked to the configured agent. The model sees the routing policy and ticket text, never the reference label. All four runs use the same settings (temperature `0`, seed `42`, thinking off, and a 16-token output cap) so you can compare the effects of changing the prompt.

| Prompt | What it prioritizes | What to look for |
| --- | --- | --- |
| Baseline | Billing topics before other cues | A broken invoice download can go to billing instead of bug |
| Bug-first | Specific failure cues before billing | Can catch the broken invoice download and refund form, but misroute a refund-status question that mentions an earlier failure |
| Feature-first | “Add” or “get” before billing | Can catch new billing features, but mistake “I get a blank report” for a feature request |
| Conservative | Only explicit error codes override billing | Aims to recover a clear bug without introducing new mistakes; the specialists cover more cases in their own categories |

The prompts deliberately prioritize different cues. Compare the actual predictions: scores can vary with the model, quantization, and Ollama version.

Open the printed dataset link. **Experiments** shows the four `client-*` experiments. Compare their **Summary Feedback** to see four scores: `accuracy`, `precision`, `recall`, and `f1`. Accuracy is the fraction of tickets routed correctly. Precision, recall, and F1 use macro averaging: each routing label contributes equally to the overall score. On this balanced dataset, macro recall equals accuracy. The scores use the same predictions, with no extra model calls.

Open a ticket run to see whether `exact_match` returned `True` or `False`, and expand `stream_route` to inspect the prompt, response, and model trace. The script prints the four summary scores and median (p50) request metrics:

- **Latency:** wall time from starting the request to consuming the full stream. The first request can include model loading time
- **Time to first token (TTFT):** wall time until the first chunk with visible, non-whitespace text, ignoring thinking-only chunks
- **Tokens:** input, output, and their sum, using the counts reported by Ollama rather than estimates from text length
- **Provider cost:** not applicable for local inference. There’s no per-token provider bill, and the script doesn’t estimate hardware or electricity costs

**Pairwise Experiments** shows all six `client-pairwise-*` comparisons: each candidate against baseline, plus Bug-first vs. Feature-first, Bug-first vs. Conservative, and Feature-first vs. Conservative. These comparisons reuse the Boolean `exact_match` results; they don’t make additional model calls or run a second evaluator. A correct answer beats an incorrect one. Two identical correctness results tie, whether both answers were right or both were wrong. The script prints latency, TTFT, and token deltas separately so they don’t change what a correctness win means.

If your local UI uses a randomized port, set `LANGSMITH_WEB_URL` in the root `.env` to the `LANGSMITH_URL` from the LangSmith checkout’s `.env.ports.override`. This changes the printed link, not where the script writes results.

### Compare multiple metrics: rock-paper-scissors

Run [rock-paper-scissors](langsmith-evaluation-quickstart/rock_paper_scissors.py) to compare three bots on winning and playing fair. This example uses the same LangSmith `.env` but doesn’t need Ollama or an LLM judge.

```sh
mise x uv@0.13.4 -- uv run --locked --project langsmith-evaluation-quickstart langsmith-evaluation-quickstart/rock_paper_scissors.py
```

Each dataset row stores one three-throw list, `throws: [prev-1, prev, current]`. The harness gives each bot the first two throws as history and exposes the third only through `peek()`, which only Cheater calls. Each run generates 100 sequences, with every throw drawn independently and uniformly from rock, paper, and scissors. All three bots play the same 100 rounds.

- **Rock Thrower** always throws rock
- **Cheater** flips a fair coin each round: peek at the current throw and counter it, or play exactly like Honest without peeking
- **Honest** sees only the previous two throws. If they match, it counters the last throw. If they differ, it flips a coin: pick a uniformly random move or counter the last throw anyway

Each row also stores a reference output, `{"move": ...}`, sampled uniformly and independently to model a human throwing at random. This is an example response, not an answer key: it can win, tie, or lose against `current`.

The `win` evaluator scores the bot’s move against the latest input throw (`current`), not against the reference move: `1` for a win, `0.5` for a tie, and `0` for a loss. Open the printed dataset link and compare all three experiments. Their **Summary Feedback** shows `win_rate` (the average `win` score across rounds) and `fair_play` (whether the evaluator flagged the experiment for possible unfair play).

Separately, the fairness evaluator counts outright wins, not tie points. It looks only at outcomes, not whether the bot peeked. Without peeking, any move beats exactly one of the three equally likely, independent user throws. We use an exact one-sided binomial test to ask how likely a fair bot with a 1-in-3 chance of winning each round would be to win at least this many rounds. If that probability is below 5%, `fair_play` is `0` (flagged); otherwise it’s `1` (not flagged). In 100 rounds, 42 or more wins triggers the flag.

| Bot | Expected win rate |
| --- | --- |
| Rock Thrower | 50% |
| Cheater | 75% |
| Honest | 50% |

Against independent uniform throws, a bot that doesn’t peek wins, ties, and loses equally often on average, for a mean score of 0.5. Cheater scores 1 when it peeks and averages 0.5 otherwise, for an expected score of 0.75. A single run can differ. A fair bot can get lucky and be flagged, and a bot that peeks can go unflagged. The test doesn’t prove cheating or measure how often a bot peeked, and the baseline doesn’t apply to opponents with biased or correlated throws. The three-way comparison shows both scores without declaring an overall winner.

Open **Pairwise Experiments** on the same dataset page for all three saved matchups: Rock Thrower vs. Cheater, Rock Thrower vs. Honest, and Cheater vs. Honest. Each matchup shows two feedback keys and reuses the existing results:

- **`pairwise_win`** compares the bots’ throws directly, not their throws against the user: `1` for the winner, `0` for the loser, and `0.5` for both on a tie
- **`pairwise_fair_play`** compares the bots’ experiment-wide `fair_play` verdicts: `1` if not flagged and `0` if flagged. Identical verdicts tie. The same verdict appears on each row so you can compare it in the pairwise view; it does not say whether a bot played fairly on that round

Rerun the script to create a fresh dataset with both criteria. Existing pairwise experiments are unchanged. Use the three-way view to see all three bots’ win rates against the user and fairness verdicts in one place.

### Prompt engineering

Use `langsmith-prompt-engineering-quickstart/` for the [prompt engineering quickstart](https://docs.langchain.com/langsmith/prompt-engineering-quickstart).

### Cloud deployment

Use `langsmith-deployment-quickstart/` for the [cloud deployment quickstart](https://docs.langchain.com/langsmith/deployment-quickstart). A deployed service cannot reach the Ollama server on your Mac through localhost.

### LangSmith Chat

Try [LangSmith Chat](https://docs.langchain.com/langsmith/chat) in the UI. The `langsmith-chat/` folder is available for notes.

### Insights

Follow the [Insights guide](https://docs.langchain.com/langsmith/insights) in the UI. The `langsmith-insights/` folder is available for notes.

### Issues and Engine

Try [Engine](https://docs.langchain.com/langsmith/ask-engine) in the UI. The `langsmith-engine/` folder is available for notes.
