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

In your local LangSmith UI, [create an agent for tracing](https://docs.langchain.com/langsmith/create-an-agent#name-an-agent-traced-from-outside-langsmith) and copy its **Agent ID**, not its display name. Then edit the Git-ignored `~/quickstarts/.env`:

```dotenv
LANGSMITH_ENDPOINT=http://localhost:1980/api/v1
LANGSMITH_API_KEY=<your-local-langsmith-api-key>
LANGSMITH_AGENT_ID=<your-agent-id>
LANGSMITH_AGENT_ENVIRONMENT=local
```

Replace the placeholders. If `LANGSMITH_API_KEY` already contains a key issued by your local instance, keep it. Remove `LANGSMITH_PROJECT` if you added it from an earlier version of this example. For randomized ports, replace `1980` with `NGINX_HOST_PORT` from the LangSmith checkout’s `.env.ports.override`.

The tracing quickstart reads this file directly; there’s nothing to export or source. Tracing is always on, so don’t add `LANGSMITH_TRACING`. Ollama defaults to `qwen3.5:9b` unless you set `OLLAMA_MODEL`. For inference without tracing, use the Ollama smoke test above.

## Quickstarts

All commands below assume you’re already at the quickstarts repository root.

### Tracing

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if it is not already available. On macOS:

```sh
brew install uv
```

Run the example:

```sh
uv run --locked --project langsmith-tracing-quickstart langsmith-tracing-quickstart/app.py
```

If you manage uv with mise and the shim has no default version, use this instead:

```sh
mise x uv@0.13.4 -- uv run --locked --project langsmith-tracing-quickstart langsmith-tracing-quickstart/app.py
```

`--project` tells uv which example’s lockfile and virtual environment to use. There’s nothing to activate.

The example uses Ollama’s native Python client to call `http://127.0.0.1:11434`. It does not use the OpenAI SDK.

The default run asks two questions. The second turn gets the first question and answer as conversation history. To use your own prompts, pass one quoted argument per turn:

```sh
uv run --locked --project langsmith-tracing-quickstart langsmith-tracing-quickstart/app.py "What does LangSmith trace?" "Give me an example of one of those spans."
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

Use `langsmith-evaluation-quickstart/` for the [evaluation quickstart](https://docs.langchain.com/langsmith/evaluation-quickstart) and [pairwise evaluation](https://docs.langchain.com/langsmith/evaluate-pairwise#how-to-run-a-pairwise-evaluation).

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
