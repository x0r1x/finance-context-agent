# finance-context-agent

[Русский](README.ru.md) · **English**

Answer financial questions over finance-context-builder slices.

A cash-flow workbook does not fit in a model context. This service answers one financial question by reading a book that [finance-context-builder](https://github.com/x0r1x/finance-context-builder) has already parsed. It loads the job passport and the period axes, searches rows by label, and sends the model only the observations those rows need. A number in the answer is a string from the Excel cache. Every such number matches a citation value or that citation's `period_id`. An empty cell and a `not_applicable` cell stay empty.

The questions the agent asks the user are in Russian, because the prompts are Russian.

## Contents

- [Where the workbook comes from](#where-the-workbook-comes-from)
- [Requirements](#requirements)
- [Environment](#environment)
- [Local run](#local-run)
- [Docker](#docker)
- [Full stack](#full-stack)
- [Ask a question](#ask-a-question)
- [HTTP API](#http-api)
- [Chat clients](#chat-clients)
- [When an answer is accepted](#when-an-answer-is-accepted)
- [Sessions](#sessions)
- [Checks](#checks)
- [Live check](#live-check)

## Where the workbook comes from

Excel is parsed by finance-context-builder. Upload stays on the parser, `POST /v1/context-jobs`, and the agent starts from a finished job. A question about a row calls the parser over HTTP. The model chooses `search_rows` (labels, no cache), `read_cells` (cache, formula, direct inputs), `book_brief` (raw section endpoints), or `data_quality` (excluded rows, check rows, cache warnings, mapping totals). The file is not sent to the model. `graph.json` stays on the parser. Formulas stay as the cache stored them. This repository does not import the `finance_context` package.

A row the parser left without a concept is still found by its label. Its `concept_id` stays empty.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/), or Docker.
- finance-context-builder listening on `http://127.0.0.1:8080`, with the job in `succeeded`.
- An OpenAI-compatible model on `http://127.0.0.1:1234/v1`. LM Studio on the host is the expected server.
- Gemma on that chat endpoint writes the reply and calls tools. CLM on `RANKER_BASE_URL` chooses `books` or `other` on every turn, then Gemma speaks. A named summary is that choice, then code runs `open_book` and `book_brief`, then Gemma without tools. A row question uses lexical search and, when several labels match, one more CLM choice. A CLM error does not block a book question.
- Redis 8 for dialog checkpoints. `docker compose` starts it. A host process needs a Redis you can reach at `REDIS_URL`.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `PARSER_BASE_URL` | `http://127.0.0.1:8080` | Parser. Inside the container a loopback host is rewritten to `host.docker.internal`. The base does not gain `/v1` |
| `PARSER_TIMEOUT_SEC` | `15` | Parser HTTP timeout, seconds. Greater than 0 |
| `LLM_BASE_URL` | `http://127.0.0.1:1234/v1` | Model. Inside the container a loopback host is rewritten to `host.docker.internal` |
| `LLM_API_KEY` | empty | Sent as `Authorization: Bearer …` when set |
| `LLM_MODEL` | `local` | Model name sent to the LLM server |
| `LLM_TIMEOUT_SEC` | `60` | Model HTTP timeout, seconds. Greater than 0 |
| `LLM_TEMPERATURE` | `0` | Sampling temperature, from 0 to 2 |
| `RANKER_BASE_URL` | `http://127.0.0.1:8700/v1/systemone` | CLM choice. Inside the container a loopback host is rewritten to `host.docker.internal`. The path is kept. Every turn chooses `books` or `other`. Several row labels or file names ask it again |
| `RANKER_API_KEY` | empty | Sent as `Authorization: Bearer …` when set |
| `RANKER_MODEL` | `clm-latest` | Model name sent to the ranker |
| `REDIS_URL` | `redis://localhost:6379/0` | Dialog checkpoints. An unset Compose value is `redis://:devpassword@redis:6379/0`. `REDIS_PASSWORD` changes that password |
| `HOST` | `0.0.0.0` | Bind address of the process. Compose always sets `0.0.0.0` |
| `PORT` | `8090` | Bind port of the process |
| `CHECKPOINT_TTL_MINUTES` | `1440` | Idle lifetime of a checkpoint, at least 1 minute |
| `CHECKPOINT_REFRESH_ON_READ` | `true` | Reading a thread resets that lifetime |
| `LOCK_TTL_SEC` | `900` | How long a dead run holds a thread, at least 1 second |
| `RECURSION_LIMIT` | `40` | LangGraph step cap for one invoke, at least 1 |
| `CONTENT_BUDGET` | `4` | Content steps before a new gap closes the turn, at least 1 |
| `CLARIFY_BUDGET` | `2` | Clarification replies before the turn closes, at least 1 |
| `OBSERVATION_CAP` | `48` | Observations kept for one answer, from 1 to 48 |
| `CATALOG_SEARCH_LIMIT` | `32` | Catalog hits requested per needle, from 1 to 100 |
| `PRECEDENT_DEPTH` | `2` | Precedent graph depth, from 0 to 3 |
| `DEPENDENT_DEPTH` | `2` | Dependent graph depth for an influence question, from 1 to 3 |
| `MAX_DEPENDENT_ROWS` | `4` | Dependent rows for an influence question, from 1 to 8 |
| `DEPENDENT_OBSERVATION_LIMIT` | `8` | Observations requested per dependent row, from 1 to 48 |
| `LANGGRAPH_STRICT_MSGPACK` | `true` | Strict checkpoint serialization |

Copy `.env.example` to `.env` to override a default. `uv run` and Compose both read that file. The file is optional for Compose. A blank value keeps the default. A value in the file replaces the default. A number outside the range in the table stops the process at startup. The process environment wins over `.env`. An unset `REDIS_URL` is `redis://:devpassword@redis:6379/0` inside Compose. `REDIS_PASSWORD` is the password of that Redis. Inside the container, loopback hosts of the parser, the model, and the ranker become `host.docker.internal`.

The public `model` field of a completion is always `finance-context-agent`. `LLM_MODEL` is only the name sent upstream.

## Local run

```bash
uv sync
uv run finance-context-agent
```

`uv sync` creates `.venv` from `uv.lock`. `uv run` uses that environment.

```bash
curl -s http://127.0.0.1:8090/healthz
curl -s http://127.0.0.1:8090/readyz
```

`GET /healthz` is process liveness: `{"status":"ok"}`. `GET /readyz` is 200 when Redis answers `PING` and the parser's own `/readyz` answers. Otherwise it is 503:

```json
{"status": "unavailable", "redis": false, "parser": true}
```

The route schema is also on [Swagger UI](http://127.0.0.1:8090/docs).

## Docker

Parser and LM Studio stay on the host. Compose runs the agent and Redis.

```bash
docker compose up --build
```

The API is published on `127.0.0.1:8090`. The process binds `PORT` (default 8090); the compose port mapping uses the same `PORT`. Redis is on the compose network only; port 6379 is not published. The compose password `devpassword` is the local default; `REDIS_PASSWORD` changes it. The parser and the model must listen on the host gateway, because the container calls `host.docker.internal`.

## Full stack

`stack/docker-compose.yml` builds and runs the whole project: finance-context-builder, finance-analysis-service, this agent, two Redis instances and one MinIO. The Compose project is `finance-stack`. The models (LLM, CLM, embedding, rerank) stay outside; the stack only points at them.

| Service | Host port | Notes |
| --- | --- | --- |
| `finance-context` (builder) | `127.0.0.1:8080` | Redis database 0 |
| `finance-analysis` | `127.0.0.1:8088` | Redis database 1. Worker and scheduler run inside the container |
| `agent` | `127.0.0.1:8090` | Own Redis `agent-redis`, database 0, port not published. Calls the builder only |
| `redis` | `127.0.0.1:6379` | Password `REDIS_PASSWORD` (default `devpassword`). The agent Redis uses the same password |
| `minio` | `127.0.0.1:9000`, console `9001` | Bucket `finance-context`, region `ap-northeast-1`, user and password `minioadmin` |

Settings come from `stack/.env`. Compose reads it only to fill `${...}` in the compose file; it is not passed into the containers. `stack/.env.example` lists every variable with its default. The file is optional. Model URLs are the main reason to create it: `AGENT_LLM_*` and `AGENT_RANKER_*` for the agent, `FAS_EMBED_*`, `FAS_RERANK_*`, `FAS_CLM_*` and `FAS_LLM_*` for the analysis service. A model stage of the analysis service stays off until its URL and model name are both set. A model on the host is reached as `host.docker.internal`.

Builder and analysis service are built from sibling checkouts: clone `finance-context-builder` and `finance-analysis-service` next to this repo. `FCB_CONTEXT` and `FAS_CONTEXT` in `stack/.env` change those paths. A relative path is resolved from `stack/`. The defaults:

```bash
FCB_CONTEXT=../../finance-context-builder
FAS_CONTEXT=../../finance-analysis-service
```

```bash
cp stack/.env.example stack/.env   # optional
docker compose -f stack/docker-compose.yml up -d --build --wait
scripts/stack-smoke.sh path/to/book.xlsx
docker compose -f stack/docker-compose.yml down
```

`stack-smoke.sh` checks readiness of the three services. With an `.xlsx` it also uploads the book to the builder, waits for the job, loads it into the analysis service, prints a one-line book summary, and prints `GET /v1/models` of the agent. `SMOKE_TIMEOUT_SEC` (default 300) bounds each wait. The job must end as `succeeded`; the analysis service does not load a `degraded` one.

Without bank models, the optional `local-models` profile adds `clm`, an emulator of the CLM choice model on top of Ollama on the host (`gpt-oss:20b` by default; a dev stand-in, not the bank CLM). Set the model URLs in `stack/.env` and start the profile; see `stack/clm-emulator/README.md`. The analysis service maps rows only when an embedding or rerank model is set; `bge-m3` in Ollama works (`ollama pull bge-m3`). A cold local model answers slower than the analysis service defaults (embed 2 s, CLM 10 s), so the example raises both timeouts.

```bash
docker compose -f stack/docker-compose.yml --profile local-models up -d --build --wait
```

```bash
AGENT_LLM_BASE_URL=http://host.docker.internal:11434/v1
AGENT_LLM_MODEL=gpt-oss:20b
AGENT_RANKER_BASE_URL=http://clm:8700/v1/systemone
FAS_CLM_BASE_URL=http://clm:8700/v1/systemone
FAS_CLM_MODEL=clm-emulator
FAS_CLM_TIMEOUT_SEC=120
FAS_EMBED_BASE_URL=http://host.docker.internal:11434
FAS_EMBED_MODEL=bge-m3
FAS_EMBED_TIMEOUT_SEC=60
```

`down -v` also removes the volumes (Redis, MinIO, builder data, analysis data). Do not run the own local Compose files of the builder or the analysis service, or the root `docker-compose.yml` of this repo, at the same time: they publish the same host ports.

## Ask a question

`POST /v1/chat/completions`. The body is a chat completion plus `job_id` and `thread_id`. The same two values may be sent as `X-Job-Id` and `X-Thread-Id`. A non-empty body field wins over the header. An empty body field falls through to the header.

```bash
curl -sS http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "job_id": "<job_id from the parser>",
    "thread_id": "dialog-1",
    "messages": [{"role": "user", "content": "Какой DSCR в 2030?"}]
  }'
```

`job_id` matches `^[A-Za-z0-9._-]{1,128}$`. `thread_id` matches `^[A-Za-z0-9_-]{1,255}$`. Omit `thread_id` and the agent derives a stable id from the first user message and the optional `user` field: `c` plus 32 hex characters of SHA-256. The same opening returns the same id. A later request that includes the assistant reply continues that dialog. Open WebUI sends its chat id in `X-Thread-Id`, so a new chat does not share that dialog. A derived id repeats an open pause only when the same question arrives again with no assistant reply. Omit `job_id` and a question that needs a book lists succeeded books by file name and waits:

```text
Какую книгу открыть?
- model.xlsx
```

Send the next user message on the same `thread_id` with the file name. A name it cannot match is asked once more: `Не нашёл такую книгу. Назовите файл ещё раз.`

A finished completion looks like this. `id` and `created` vary.

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "created": 0,
  "model": "finance-context-agent",
  "thread_id": "dialog-1",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "DSCR в 2030 — 1.25."},
      "finish_reason": "stop"
    }
  ],
  "awaiting_user": false,
  "satisfactory": true,
  "gaps": [],
  "citations": [
    {
      "row_key": "row-dscr",
      "period_id": "2030",
      "cell": "C10",
      "value": "1.25",
      "value_status": "cached"
    }
  ],
  "steps": []
}
```

`finish_reason` is always `stop`. The model writes the assistant text and decides which tool to call. A follow-up on the same `thread_id` is a new turn: the open book stays, tool results from the previous turn do not, and a question such as `А почему?` makes the model call `read_cells` again. A different `job_id` on a thread that already has a book is 409 `job_mismatch`. `awaiting_user` stays in the response and is false: the graph does not pause.

Several catalog rows come back from `search_rows` without values. The model asks in words which row is meant and, on the next turn, calls `read_cells` with the chosen `row_key`. An empty search is "не нашёл", not a claim that the row does not exist. `data_quality` returns excluded rows, cache warnings, check rows, scale, and mapping totals for the model to say. A calculated number is a `calculate` result whose every name is a cell read earlier in the turn.

`stream: true` waits until the turn finishes, then returns `text/event-stream`: one chunk whose `delta.content` is the full pause or answer, a second chunk with an empty `delta` and `finish_reason` `stop`, then the line `data: [DONE]`. Newlines in the text stay inside the JSON. This is not token streaming of the model. `stream: false` is the JSON body above. A request that fails before the turn still returns `{"error": "<code>"}`, including when `stream` is true. The `model` field of the request is ignored. An `Authorization` header is ignored.

## HTTP API

- `GET /healthz` — process liveness.
- `GET /readyz` — Redis and the parser. 503 when either is down.
- `GET /v1/models` — the single model id `finance-context-agent`.
- `POST /v1/chat/completions` — one turn, or a resume of a paused turn.

An error body is always `{"error": "<code>"}`.

| code | HTTP |
| --- | --- |
| `messages_required` | 400 |
| `last_message_not_user` | 400 |
| `user_message_required` | 400 |
| `bad_thread_id` | 400 |
| `bad_job_id` | 400 |
| `thread_busy` | 409 |
| `job_mismatch` | 409 |
| `upstream_unavailable` | 503 |

The last message must be `user`. `content` is a string, or a list of parts whose `text` fields are joined.

A book that is still building is a normal 200. The assistant text is `Книга ещё собирается.` and `satisfactory` is false. An unknown job id is `Книга не найдена.`, also 200. There is no succeeded book to choose from: `Готовых книг нет.` A network error, a timeout, or an HTTP 5xx from the parser or the model is 503 `upstream_unavailable`. The parser client waits 15 seconds (`PARSER_TIMEOUT_SEC`). The model client waits 60 seconds (`LLM_TIMEOUT_SEC`).

`gaps` names what failed. Examples: `report_not_ready`, `not_found`, `number:…`, `cell:…`, `scale:…`, `precedent`, `compare_sides`, `schema`, `clarify`. A citation carries `row_key`, `period_id`, `cell`, and when present `value` and `value_status` (`cached`, `empty`, `zero_explicit`, `not_applicable`). `steps` records the search and the observation calls of the turn.

## Chat clients

Open WebUI and LibreChat call the agent as an OpenAI-compatible chat server. The base URL is the `/v1` root: `http://127.0.0.1:8090/v1` from the host, or `http://host.docker.internal:8090/v1` from a chat container. The agent does not check the API key.

Open WebUI: Admin → Connections → OpenAI. Use that URL, Provider Default, and any key. After Verify Connection succeeds, Model IDs can stay empty, or set `finance-context-agent`. Leave conversation titles on another model. A title request to this agent is a question about the book.

LibreChat, in `librechat.yaml`:

```yaml
endpoints:
  custom:
    - name: "Finance"
      apiKey: "local"
      baseURL: "http://host.docker.internal:8090/v1"
      models:
        default: ["finance-context-agent"]
        fetch: true
      titleConvo: false
      modelDisplayLabel: "Finance"
```

`titleConvo: false` keeps the dialog name in LibreChat. A title request would otherwise open another turn on this agent.

## When an answer is accepted

`satisfactory` is true when every number in the assistant text is a cache value from this turn, a formula or precedent number, a period id, a `calculate` result from this turn, or an integer literal of that expression, and a cell citation was published when the text contains a number. A book-brief endpoint with no cell citation is not satisfactory. A scale other than 1 is named; if the model omits it, the scale word from the observation is appended.

A number the turn does not confirm is replaced with `Подтверждённого числа в срезе нет.` When the question asks how a row is calculated (`почему`, `из чего`, `как считается`, `какая формула`, `why`) and the observation has a formula text or a direct precedent, the answer quotes that formula text or a precedent cell.

A greeting is one CLM choice of `books` or `other`, then one Gemma chat. A named summary is that choice, then `open_book` and `book_brief` in code, then Gemma without tools. A row question uses lexical search and, when several labels match, one more CLM choice. A named row with no named period is read across its whole axis. `OBSERVATION_CAP` limits only a model `read_cells` call. A truncated series is marked on the tool result.

## Sessions

One `thread_id` is one dialog. Threads do not share citations or the chosen book. Every agent replica reads the same Redis, so another process can continue a dialog. A checkpoint lives for 24 hours of idle time (`CHECKPOINT_TTL_MINUTES`) and the timer resets when the thread is read (`CHECKPOINT_REFRESH_ON_READ`). Memory does not cross threads.

One run at a time holds a thread. A second request receives 409 `thread_busy` and does not cancel the first. A run that dies releases the thread within 15 minutes (`LOCK_TTL_SEC`).

## Checks

```bash
uv run ruff check src tests
uv run pytest
```

The suite fakes the parser and the model. `tests/test_redis_checkpoint.py` starts Redis 8 in Docker, pauses a dialog, and resumes it on a new graph pointed at the same Redis. It is skipped when Docker is not installed.

### Live check

Redis, the parser, and LM Studio are already running, and the agent is already listening. `scripts/run.sh` sends HTTP only. The workbook stays on the parser. A question goes out only when `JOB_ID` is set.

```bash
bash scripts/run.sh
JOB_ID=<parser job_id> bash scripts/run.sh 'Какой DSCR в 2030?'
THREAD_ID=<thread_id from summary.txt> JOB_ID=<parser job_id> bash scripts/ask.sh 'Наблюдённый'
```

`bash scripts/run.sh` checks `GET /healthz`, `GET /readyz` (Redis and the parser both answer), and the 400 responses that return before the lock and the model: `messages_required`, `last_message_not_user`, `user_message_required`, `bad_thread_id`, and `bad_job_id` from the body and from `X-Job-Id`.

A question writes `completion.json`. The check requires HTTP 200, `object` `chat.completion`, `model` `finance-context-agent`, and `finish_reason` `stop`. `awaiting_user: true` is a successful check. The assistant text is the pause, and `satisfactory` stays with the book and the model. The third command sends the next user message on that `thread_id`. The server decides whether that resumes the pause or starts a new turn.

The run directory is `out/<timestamp>/`:

```text
healthz.json  readyz.json  summary.txt
error-messages.json  error-role.json  error-empty.json
error-thread.json  error-job.json  error-header-job.json
ask.json  completion.json
```

Each error response sits next to the request that produced it (`*.request.json`). `ask.json` and `completion.json` are written only when `JOB_ID` is set. Override `BASE_URL` (default `http://127.0.0.1:8090`), `OUT_DIR` (default `./out`), `RUN_DIR`, `THREAD_ID`, `QUESTION`, and `CHAT_TIMEOUT_SEC` (default 180, one POST). A client timeout leaves the turn running. The thread stays locked until `LOCK_TTL_SEC` (default 900).
