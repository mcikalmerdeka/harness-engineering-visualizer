# Harness Engineering Visualizer

<p align="center">
  <img src="assets/header.png" alt="Harness Engineering — the runtime around the model" width="100%" />
</p>

**See what the model sees, what it can do, and what happens next.**

An interactive Streamlit app that executes and visualizes a complete agent-harness run end to end. Configure the harness, inspect the exact context, watch the model/tool loop, and read the immutable trace.

---

## What is harness engineering?

**Context engineering** decides what information enters the model's context window.

**Harness engineering** designs the entire runtime around the model:

- what context it receives,
- what actions it can take,
- how observations return,
- what state and memory persist,
- what limits and policies apply,
- how the run is observed and evaluated.

Context is one stage of the harness, not the whole product.

```text
Harness
  = context assembly
  + tool interface
  + execution loop
  + state and memory
  + limits and policies
  + observability and trace
```

This app makes each layer visible with a **real trace** built from actual model and tool events, not a hand-drawn approximation.

---

## The four stages

### 1 · Configure

Make the harness's design choices explicit before a run:

- **GPT-6 Luna** only, with reasoning effort `None`, `Low`, `Medium`, or `High`.
- Editable system prompt.
- Tool allowlist for `calculate_metric` and `get_current_time`.
- Conversation memory window with visible truncation.
- FAISS retrieval toggle, top-k, and index rebuild action.
- Max model calls, timeout, and tool-error policy (`Stop` / `Continue`).

Changes apply to the next run. Recorded traces keep their original configuration.

### 2 · Context

Inspect the exact input before spending a model call:

- Token budget by layer: system, history, retrieved knowledge, query, tool schemas, formatting.
- The actual system, history, and human messages.
- Retrieved chunks with source, page, and FAISS distance.
- The exact JSON tool schemas bound to the model.
- Raw context JSON for download.

The preview is the run contract. If the configuration, query, chat history, or index changes, the preview is marked stale and cannot be run until it is refreshed.

### 3 · Run

Execute the previewed context through an explicit loop:

1. model call,
2. tool call(s) if requested,
3. tool observation returned to the model,
4. repeat until a final answer, a limit, or an error.

Every step records latency, token usage, arguments, results, and errors. The run ends with an explicit stop reason. Chat follow-ups each build a fresh context and record their own immutable trace.

### 4 · Trace

Inspect any completed run:

- Query, timestamps, duration, stop reason, model calls, tool calls, and token usage.
- The config snapshot and a diff against the current configuration.
- The full context snapshot.
- A filterable step timeline (`All`, `Model`, `Tool`, `Error`, `Stop`).
- Raw runtime messages and downloadable raw trace JSON.
- Reuse the query in the Context stage.

---

## Why GPT-6 Luna uses the Responses API

GPT-6 Luna rejects function tools with `reasoning_effort` on `/v1/chat/completions`. This app always uses `ChatOpenAI(..., use_responses_api=True)`, which supports tools and reasoning effort together. No temperature is sent.

| Model | Provider | Model ID | Effort levels | Default |
| --- | --- | --- | --- | --- |
| GPT-6 Luna | OpenAI | `gpt-6-luna` | None, Low, Medium, High | Low |

Embeddings use OpenAI `text-embedding-3-small` over the tracked FAISS index.

---

## Features

- **Real harness trace** — model steps, tool calls, observations, errors, latency, usage, and stop reason.
- **Explicit loop** — max model calls, timeout, tool allowlist, and tool-error policy enforced in code.
- **Immutable traces** — config and context snapshots travel with each run.
- **Context preview** — the exact messages and tool schemas, with a token budget.
- **Structured retrieval** — FAISS chunks with page labels, sources, and distances.
- **Visible memory** — history truncation is recorded, never silent.
- **Provider usage** — prompt, completion, total, and reasoning tokens where available; estimates are labeled.
- **Per-turn chat traces** — every assistant message links to its own run.
- **Native Streamlit design** — Cobalt & Parchment light/dark theme, no custom CSS.
- **Setup-aware UI** — missing key, missing index, stale preview, and failed runs are recoverable states.

---

## Project structure

```text
app.py                          # Streamlit composition root
harnessviz/
  config.py                     # paths, constants, secrets
  logging_config.py             # console + best-effort file logging
  prompts.py                    # system prompt and scenarios
  models.py                     # GPT-6 Luna + embeddings
  trace.py                      # immutable trace contract
  memory.py                     # history window and truncation
  context.py                    # exact message/layer snapshot
  knowledge.py                  # FAISS load/rebuild + structured retrieval
  tools.py                      # tool registry and JSON schemas
  runner.py                     # explicit harness loop
  session.py                    # session keys and resets
  runtime.py                    # cached embeddings and knowledge base
  ui.py                         # shared presentation helpers
  views/
    configure.py                # stage 1
    context.py                  # stage 2
    run.py                      # stage 3
    trace.py                    # stage 4
    about.py                    # sidebar About panel
scripts/
  rebuild_index.py              # rebuild the FAISS index
tests/                          # pytest + Streamlit AppTest suite
.streamlit/config.toml          # Cobalt & Parchment theme
```

---

## Quick start

### 1. Install

```bash
git clone https://github.com/mcikalmerdeka/context-engineering-visualizer.git
cd context-engineering-visualizer
uv sync
```

Python 3.14 is required.

### 2. Configure credentials

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-proj-...
```

Get a key from [OpenAI Platform](https://platform.openai.com/api-keys). The app also reads Streamlit secrets on Community Cloud.

### 3. Run

```bash
uv run streamlit run app.py
```

Open `http://localhost:8501`.

### 4. Rebuild the index (only if needed)

The tracked FAISS index is used by default. Rebuild it when the source PDF or embedding model changes:

```bash
uv run python -m scripts.rebuild_index
```

---

## How to use

1. **Configure** the prompt, effort, tools, memory, retrieval, and limits.
2. **Context** — write a query, preview the exact context, and inspect the token budget.
3. **Run** — execute the harness and watch the model/tool loop.
4. **Trace** — compare the run's config with the current one, filter the timeline, and download the raw JSON.
5. **Chat** — ask follow-ups after the first run; every answer links to its own trace.

Example scenarios:

- What is STAM and why is it our North Star metric?
- Calculate STAM with 125,000 successful transactions and 500 active merchants.
- Why did AtlasPay build fraud detection in-house instead of buying it?
- How does AtlasPay prioritize features?

The handbook intentionally omits metric formulas. Calculations must go through the `calculate_metric` tool, which models a centralized metrics service.

---

## Stop reasons

| Stop reason | Meaning |
| --- | --- |
| `final_answer` | The model returned a final answer. |
| `max_steps` | The model-call limit was reached first. |
| `timeout` | The run exceeded its timeout. |
| `tool_error` | A tool failed and the policy stopped the run. |
| `model_error` | The model call failed. |

Failed runs keep their partial trace. Chat turns that do not finish still appear in the transcript with an error explanation and a trace link.

---

## Testing and linting

```bash
uv run pytest
uv run ruff check .
```

Tests run offline and mock the model. They cover the trace contract, context assembly, memory truncation, tool calculations, the explicit runner loop, and all four Streamlit stages.

---

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a Streamlit Cloud app with `app.py` as the entry point.
3. Select Python 3.14 under Advanced settings.
4. Add the secret:

```toml
OPENAI_API_KEY = "sk-proj-..."
```

5. Reboot the app.

Notes:

- The FAISS index is tracked so the app can start without re-embedding the PDF.
- Traces and chat are session-only; a page reload starts a fresh session.
- The GitHub repository is the only deployment connection.

---

## Limitations

- Traces live only for the current browser session.
- The tool allowlist is a policy simulation, not a sandbox.
- Responses are not streamed.
- Retrieval quality depends on the PDF, chunking, and embedding model.
- Token estimates are labeled; provider-reported usage is separate.
- Answers can be wrong; the trace shows the evidence to verify.

---

## Author

Developed by **Muhammad Cikal Merdeka** — Data Analyst / Data Scientist

[Email](mailto:mcikalmerdeka@gmail.com) · [GitHub](https://github.com/mcikalmerdeka) · [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)

## License

MIT
