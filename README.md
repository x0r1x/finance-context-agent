# finance-context-agent

[Русский](README.ru.md) · **English**

Answer financial questions over finance-context-builder slices.

A cash-flow workbook does not fit in a model context. This service answers one financial question by reading a book that [finance-context-builder](https://github.com/x0r1x/finance-context-builder) has already parsed. It loads the job passport and the period axes, searches rows by label, and sends the model only the observations those rows need. A number in the answer is a string from the Excel cache. Every such number matches a citation value or that citation's `period_id`. An empty cell and a `not_applicable` cell stay empty.

The questions the agent asks the user are in Russian, because the prompts are Russian.

## Contents

- [Where the workbook comes from](#where-the-workbook-comes-from)
- [Metrics and analysis-service questions](#metrics-and-analysis-service-questions)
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

Excel is parsed by finance-context-builder. Upload goes to the parser, `POST /v1/context-jobs`: the agent either gets the `job_id` of a finished job or uploads the file attached to the message itself (see "Files attached in the chat"). A question about a row calls the parser over HTTP. The model chooses `search_rows` (labels, no cache), `read_cells` (cache, formula, direct inputs), `book_brief` (raw section endpoints), or `data_quality` (excluded rows, check rows, cache warnings, mapping totals). The file is not sent to the model. `graph.json` stays on the parser. Formulas stay as the cache stored them. This repository does not import the `finance_context` package.

A row the parser left without a concept is still found by its label. Its `concept_id` stays empty.

### The user's book registry

`list_books` and `open_book` show a user only that user's own books; another user's book is never shown. The agent keeps the ownership in its own Redis (database 0, no TTL):

- `reg:user:{client}:{user_id}` — a ZSET, member `job_id`, score is the unix time of the last use;
- `reg:entry:{client}:{user_id}:{job_id}` — a HASH with the fields `added_at` (set once) and `last_used_at`.

A book enters the registry when the user sends its `job_id` (body field or `X-Job-Id`) and when `open_book` opens it; a repeat use only refreshes the time. The registry write does not check that the job exists on the parser. `list_books` returns the user's registry intersected with the parser's `succeeded` jobs, last used first; `open_book` looks up the file name only among them. One `user_id` under different clients (`openwebui`, `librechat`, `local`) is a different owner. With no books the reply is `У вас пока нет книг. Прикрепите файл Excel к сообщению.`. An unreachable Redis on the registry write is 503 `upstream_unavailable`.

### Files attached in the chat

The user attaches an Excel file to a message. The agent uploads it to the parser (`POST /v1/context-jobs`, field `file`) and adds the book to the owner's registry. Only files of the user's last message are taken, and only `.xlsx`, `.xlsm`, `.xls` (the parser's list); other attachments are skipped silently. The `<attached_files>…</attached_files>` tag is cut from the text of every message, so it reaches neither the question nor the model history. A message with no text is accepted when it has at least one Excel attachment the agent may take: the graph is not run, and the reply is `Книга {name} загружена. Что хотите узнать?` (other outcomes give the texts below). Without such an attachment, empty text is 400 `user_message_required`.

- **LibreChat**. The file bytes arrive only in "Upload to Provider" mode. The file travels inside the message as a part `{"type":"file","file":{"filename","file_data":"data:…;base64,…"}}`. Such a part is read for any client. Invalid base64, or a value without `data:…;base64,`, gets a reply to the user, not a 500.
- **Open WebUI**. The text holds only a link, `<file id=".." name=".."/>`; in Open WebUI 0.9.5 the file id sits in the `url` attribute (a bare id), and the agent takes `id`, or `url` when there is no `id`; a value that does not look like an id (`data:…`, a path) is skipped. The tag is not always added: in Open WebUI 0.9.5 (`backend/open_webui/utils/middleware.py`) it appears only when the agent's model in Open WebUI has `function_calling` set to `native` and the built-in tools are not turned off (`capabilities.builtin_tools`, on by default). This is a setup requirement for the agent's model in Open WebUI. By default Open WebUI also extracts the file's text and adds it to the request in either mode (`chat_completion_files_handler`, unless the model has `capabilities.file_context` turned off); without `native` the agent gets only that text, with no formulas and no xlsx. Turn `file_context` off for the agent's model. The tag is parsed only when the client is `openwebui` (or `local` with `AUTH_DISABLED=true`). The agent takes the file with a service key: `GET {OPENWEBUI_BASE_URL}/api/v1/files/{id}/content` with `Authorization: Bearer {OPENWEBUI_API_KEY}`. The file owner is not checked: anyone who knows a file id can open that file. A 403/404 answer is a message to the user that the file is not found or not available. A network failure or a 5xx is 503 `upstream_unavailable`.
- **One file.** The chat switches to that book (unlike an explicit `job_id`, there is no 409 `job_mismatch`), unless the turn is paused. The agent waits for a final job status (`succeeded`, `degraded`, `failed`) up to `INTAKE_WAIT_SEC`, polling `GET /v1/context-jobs/{id}` every `INTAKE_POLL_SEC`. `succeeded`: the question in the message is answered on that book. `failed` or `degraded`: `Парсер не смог разобрать {name}.` Not ready in time: `Книга {name} собирается. Спросите о ней через минуту.` (the book is already in the registry but not bound to the chat: a later question naming it opens it once it is built, and until then gets `Книга ещё собирается.`).
- **Several files.** All are uploaded and registered, the chat is not switched. The agent waits for all jobs in parallel, up to `INTAKE_WAIT_SEC` in total (not per file). The reply is built from the outcome, in file order: ready books `Загрузил книги: a.xlsx, b.xlsx. Какую открыть?` (one ready book: `Загрузил книгу a.xlsx. Чтобы открыть её, напишите её имя.`), then a line per book still building `Книга b.xlsx собирается. Спросите о ней через минуту.` and a line per failed one `Парсер не смог разобрать b.xlsx.`; `open_book` then works from the registry.
- **Parser errors.** A parser 4xx (`unsupported_media_type`, `empty_file`, `file_too_large`, …) gives `Парсер не принял файл {name}: {code}.` A 5xx or a network failure is 503 `upstream_unavailable`.

The parser's `job_id` is a content hash: uploading the same file again gives the same book.

## Metrics and analysis-service questions

Active only when `FAS_BASE_URL` is set. Without it the agent answers from the book rows only, as before.

- **Which metric.** For an open book the agent asks CLM to choose among the metrics of the analysis service (`/v1/capabilities`, the definition of each from `/v1/metrics/{id}`) plus the option "the question is not about a book metric". A clear winner is taken; otherwise, or when CLM fails, the question goes on to the row turn. The log line is `metric pick choice=… act=… top=… second=…`; the question text is not logged.
- **The reply.** Code builds it: the metric and its definition, then a table "Период | Значение | Ячейки входов" (value rounded to 2 places; a non-zero value below 0.01 keeps 4 significant digits). The cells show the input values from the service's citations, so the numbers are checked like any other cell. A period named in the question narrows the table.
- **When an input is missing.** If the service needs a row for a concept ("which row is CFADS?"), the dialog pauses and the reply is a numbered list of candidate rows (at most 8) with `awaiting_user: true`. The user answers with the number, `0` (or "ни одна", "нет такой": the book has no such row), or the exact row label. Any other text closes the pause and is treated as a new question. Code, not the model, sends the decision to the service (`concept.set` or `concept.absent`) and then asks for the metric again. The question and its options are kept in the checkpoint, so the pause survives a restart.
- **A decision applies to the whole book**, not to one user. Anyone who has the book in the registry may send it; the actor is `X-User-Id: {client}:{user_id}` (at most 128 characters, otherwise the decision is not sent). If the service is still recounting after the decision (504), the reply says the decision was sent and asks to try again in a minute.
- **Log lines** (INFO, never the user's reply): `fas call method=… path=… status=… ms=… attempt=…`, `fas ask job_id=… question_id=… subject=… options=N`, `fas decision job_id=… question_id=… kind=… binding_key=…`. WARNING: `metric catalog unavailable …`, `fas decision pending …`.
- **Unavailable service.** If the catalog cannot be read, the question goes on to the row turn and rows are answered as before. Once a metric is chosen, a loading book is `Сервис анализа ещё загружает книгу…`, an unsupported book shape is a text answer, and any other failure is 503 `upstream_unavailable`.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/), or Docker.
- finance-context-builder listening on `http://127.0.0.1:8080`, with the job in `succeeded`.
- An OpenAI-compatible model on `http://127.0.0.1:1234/v1`. LM Studio on the host is the expected server.
- Gemma on that chat endpoint writes the reply and calls tools. CLM on `RANKER_BASE_URL` chooses `books` or `other` on every turn, then Gemma speaks. A named summary is that choice, then code runs `open_book` and `book_brief`, then Gemma without tools. A row question uses lexical search and, when several labels match, one more CLM choice. A CLM error does not block a book question.
- Redis 8 for dialog checkpoints. `docker compose` starts its own Redis for the agent. A host process needs a Redis you can reach at `REDIS_URL`.

## Environment

When set, each of the parser, analysis, LLM and CLM keys goes only to its own
configured endpoint in both `Authorization: Bearer …` and `X-API-Key`. Incoming
client credentials are not forwarded and redirects are not followed.

| Variable | Default | Meaning |
| --- | --- | --- |
| `PARSER_BASE_URL` | `http://127.0.0.1:8080` | Parser. Inside the container a loopback host is rewritten to `host.docker.internal`. The base does not gain `/v1` |
| `PARSER_API_KEY` | empty | Optional service key for requests to the parser only |
| `PARSER_TIMEOUT_SEC` | `15` | Parser HTTP timeout, seconds. Greater than 0 |
| `FAS_BASE_URL` | empty | Analysis service. Empty turns it off: the agent answers from the book rows only. Inside the container a loopback host is rewritten to `host.docker.internal`. The base does not gain `/v1` |
| `FAS_API_KEY` | empty | Optional service key for requests to the analysis service only |
| `FAS_TIMEOUT_SEC` | `30` | One HTTP request to the analysis service, seconds. Greater than 0. Keep it above 20: the service holds a request that long while it loads a book |
| `FAS_WAIT_SEC` | `60` | Whole call with retries (the service is still loading the book), seconds. Greater than 0 |
| `COMPARE_BOOKS_MAX` | `4` | Other books compared with the open one in one question. Cut at start (WARNING in the log) if the worst case of `FAS_WAIT_SEC`, `PARSER_TIMEOUT_SEC` and `RANKER_TIMEOUT_SEC` does not fit `LOCK_TTL_SEC`; with `RANKER_TIMEOUT_SEC=300` it is 2. At least 1 |
| `LLM_BASE_URL` | `http://127.0.0.1:1234/v1` | Model. Inside the container a loopback host is rewritten to `host.docker.internal` |
| `LLM_API_KEY` | empty | Optional key for requests to the LLM only |
| `TLS_CERT_PATH` | empty | PEM trust bundle for LLM and CLM HTTPS only. Mount it at this path inside the container. A missing or invalid file stops startup; with no path, HTTPX trust defaults are unchanged. No client certificate |
| `LLM_MODEL` | `local` | Model name sent to the LLM server |
| `LLM_TIMEOUT_SEC` | `60` | Model HTTP timeout, seconds. Greater than 0 |
| `LLM_TEMPERATURE` | `0` | Sampling temperature, from 0 to 2 |
| `RANKER_BASE_URL` | `http://127.0.0.1:8700/v1/systemone` | CLM choice. Inside the container a loopback host is rewritten to `host.docker.internal`. The path is kept. Every turn chooses `books` or `other`. Several row labels or file names ask it again |
| `RANKER_API_KEY` | empty | Optional key for requests to the CLM only |
| `RANKER_MODEL` | `clm-latest` | Model name sent to the ranker |
| `RANKER_PICK_FLOOR`, `RANKER_PICK_GAP` | `0.55`, `0.15` | A CLM choice is taken when the leader has at least `PICK_FLOOR` and beats the second by `PICK_GAP`. Change only after a run of `scripts/router_eval.py`, which reads the same variables and writes them into its result |
| `RANKER_MENU_FLOOR`, `RANKER_MENU_CAP` | `0.25`, `8` | A menu offers options at or above `MENU_FLOOR`, at most `MENU_CAP` (1 to 26, the CLM protocol limit). `MENU_FLOOR` above `PICK_FLOOR` stops the start |
| `WHY_FINDINGS_SHOWN` | `5` | Audit notes listed in a "why" answer; the rest is counted as "and N more". At least 1 |
| `CLIENT_KEY_OPENWEBUI` | empty | Key of the Open WebUI client. A request with `Authorization: Bearer <key>` is that client. An empty key is never accepted |
| `CLIENT_KEY_LIBRECHAT` | empty | Key of the LibreChat client, same rule |
| `AUTH_DISABLED` | `false` | `true` skips the key check: the client is `local`, and a missing user header means user `local`. For local debugging only. With no key set and this `false`, every request to `/v1/chat/completions` and `/v1/models` is 401 |
| `USER_HEADER` | `X-User-Id` | Header with the user id |
| `THREAD_HEADER` | `X-Thread-Id` | Header with the chat id |
| `OPENWEBUI_BASE_URL` | empty | Open WebUI address for downloading chat files. Inside the container a loopback host is rewritten to `host.docker.internal`. Empty: Open WebUI files are not taken |
| `OPENWEBUI_API_KEY` | empty | Open WebUI service key (`Authorization: Bearer …`). Empty: Open WebUI files are not taken |
| `INTAKE_WAIT_SEC` | `60` | How long to wait for an uploaded book to become ready, seconds. At least 0 |
| `INTAKE_POLL_SEC` | `2` | How often to ask the parser for a waiting job's status, seconds. Greater than 0 |
| `REDIS_URL` | `redis://localhost:6379/0` | Dialog checkpoints. An unset value in Compose is `redis://:devpassword@agent-redis:6379/0`; the shell variable `REDIS_PASSWORD` changes that password |
| `HOST` | `0.0.0.0` | Bind address of the process. Compose always sets `0.0.0.0` |
| `PORT` | `8090` | Bind port of the process |
| `AGENT_ENGINE` | `legacy` | Server choice for new dialogs, either `legacy` or `v2`. The experimental `v2` currently handles uploads and their status only. |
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
| `TRACE_DEEP_DEPTH` | `8` | Depth of the chain for a "where does this number come from" question, from 2 to 32 |
| `TRACE_CHAIN_ROWS` | `12` | Rows named in such a chain, from 1 to 40 |
| `TRACE_CHAIN_INPUTS` | `3` | Inputs of an analysis metric whose chain is walked to the inputs, from 1 to 8 |
| `LANGGRAPH_STRICT_MSGPACK` | `true` | Strict checkpoint serialization |

Copy `.env.example` to `.env` to override a default. `uv run` and Compose both read that file. The file is optional for Compose. A blank value keeps the default. A value in the file replaces the default. A number outside the range in the table stops the process at startup. The process environment wins over `.env`. In Compose, `REDIS_URL` and `REDIS_PASSWORD` come from the shell, not from this file; an unset `REDIS_URL` is `redis://:devpassword@agent-redis:6379/0`. Inside the container, loopback hosts of the parser, the model, and the ranker become `host.docker.internal`.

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

Parser and LM Studio stay on the host. Compose runs the agent and its own Redis. The files are in `deploy/`.

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

The API is published on `127.0.0.1:8090`; `AGENT_HOST_PORT` changes the host port. The process inside the container always binds 8090. Redis (`agent-redis`) is on the compose network only; port 6379 is not published. The compose password `devpassword` is the local default; the shell variable `REDIS_PASSWORD` changes it. The parser and the model must listen on the host gateway, because the container calls `host.docker.internal`. Agent settings come from `.env` in the repo root. Compose does not read that file for `${...}` substitution, so `REDIS_URL` and `REDIS_PASSWORD` in it do not apply in the container. To point the agent at another Redis, set `REDIS_URL` in the shell (or pass `--env-file .env`).

## Full stack

`deploy/docker-compose.yml` plus `deploy/docker-compose.override.yml` build and run the whole project: finance-context-builder, finance-analysis-service, this agent, two Redis instances and one MinIO. The Compose project is `finance-context-agent`. The models (LLM, CLM, embedding, rerank) stay outside; the stack only points at them.

| Service | Host port | Notes |
| --- | --- | --- |
| `finance-context` (builder) | `127.0.0.1:8080` | Redis database 0 |
| `finance-analysis` | `127.0.0.1:8088` | Redis database 1. Worker and scheduler run inside the container |
| `agent` | `127.0.0.1:8090` | Own Redis `agent-redis`, database 0, port not published. Calls the builder only |
| `redis` | `127.0.0.1:6379` | Password `REDIS_PASSWORD` (default `devpassword`). The agent Redis uses the same password |
| `minio` | `127.0.0.1:9000`, console `9001` | Bucket `finance-context`, region `ap-northeast-1`, user and password `minioadmin` |

Each service reads its own settings. The agent reads `.env` in this repo. The builder and the analysis service read `.env` in their own checkouts; the override file replaces only container-network addresses (Redis, MinIO, the builder URL). Host ports are shell variables: `AGENT_HOST_PORT` (8090), `BUILDER_HOST_PORT` (8080), `FAS_HOST_PORT` (8088), `REDIS_HOST_PORT` (6379), `MINIO_HOST_PORT` (9000), `MINIO_CONSOLE_HOST_PORT` (9001), `CLM_HOST_PORT` (8700). `REDIS_PASSWORD`, `MINIO_ROOT_USER` and `MINIO_ROOT_PASSWORD` are shell variables too.

Builder and analysis service are built from sibling checkouts: clone `finance-context-builder` and `finance-analysis-service` next to this repo. The shell variables `FCB_CONTEXT` and `FAS_CONTEXT` change those paths; a relative path is resolved from `deploy/`. The defaults are `../../finance-context-builder` and `../../finance-analysis-service`. A Git URL as context does not work in Docker Desktop for Windows (Compose 5.0.2): buildx bake reads it as a file path. Clone the repos side by side instead.

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml up -d --build --wait
scripts/stack-smoke.sh path/to/book.xlsx
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml down
```

The Open WebUI chat lives in its own file, so the command above starts only the three services and their stores. To add the chat, pass the third file:

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml -f deploy/docker-compose.openwebui.yml up -d --build --wait
```

It opens at `http://127.0.0.1:3000` (the port is `OPEN_WEBUI_HOST_PORT`, 3000 by default) without a login: everyone who opens it is one user with shared books. For the agent to accept it, set `CLIENT_KEY_OPENWEBUI=local` in `.env` (pass another key to Compose too: `--env-file .env`). To attach books in the chat, create a key in Open WebUI (Settings → Account → API keys), put it in `OPENWEBUI_API_KEY` and repeat the command. To stop everything, pass the same three files to `down`. The image is pinned by digest to the build checked with the agent: Open WebUI 0.14.0 (`main-slim` of 2026-12-07); to update it, check the chat with a book and replace the digest.

`stack-smoke.sh` checks readiness of the three services. With an `.xlsx` it also uploads the book to the builder, waits for the job, loads it into the analysis service, prints a one-line book summary, and prints `GET /v1/models` of the agent. `SMOKE_TIMEOUT_SEC` (default 300) bounds each wait. The job must end as `succeeded`; the analysis service does not load a `degraded` one.

Without bank models, the optional `local-models` profile adds `clm`, an emulator of the CLM choice model on top of Ollama on the host (`gpt-oss:20b` by default; a dev stand-in, not the bank CLM). The `clm` service reads `.env` in this repo (`OLLAMA_BASE_URL`, `CLM_EMULATOR_*`; see `.env.example`; `OLLAMA_BASE_URL` is a container address, `host.docker.internal`); see `deploy/clm-emulator/README.md`. The analysis service maps rows only when an embedding or rerank model is set; `bge-m3` in Ollama works (`ollama pull bge-m3`). The first request to a cold model waits while Ollama loads it from disk: `gpt-oss:20b` took 84–163 s. The agent waits 60 s by default (`LLM_TIMEOUT_SEC`, `RANKER_TIMEOUT_SEC`), the analysis service even less (embed 2 s, CLM 10 s). If the client disconnects first, Ollama aborts the load, and the next request starts it again. So the examples below raise the timeouts.

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml --profile local-models up -d --build --wait
```

In `.env` of this repo:

```bash
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_MODEL=gpt-oss:20b
RANKER_BASE_URL=http://clm:8700/v1/systemone
LLM_TIMEOUT_SEC=300
RANKER_TIMEOUT_SEC=300
```

In `.env` of the analysis service (its model settings live there, under its own names):

```bash
CLM_BASE_URL=http://clm:8700/v1/systemone
CLM_MODEL=clm-emulator
CLM_TIMEOUT_SEC=120
EMBED_BASE_URL=http://host.docker.internal:11434
EMBED_MODEL=bge-m3
EMBED_TIMEOUT_SEC=60
```

`down -v` also removes the volumes (Redis, MinIO, builder data, analysis data). Do not run the own local Compose files of the builder or the analysis service at the same time: they publish the same host ports.

## Ask a question

`POST /v1/chat/completions` and `GET /v1/models` need `Authorization: Bearer <client key>` (`CLIENT_KEY_OPENWEBUI`, `CLIENT_KEY_LIBRECHAT`); the key that matches names the client. A missing or wrong key is 401 `unauthorized`, and so is every request when no key is set and `AUTH_DISABLED` is off. `/healthz` and `/readyz` need no key. The chat request also needs the user id in the `USER_HEADER` header (`X-User-Id`): a missing header is 400 `user_required`, a value outside `^[A-Za-z0-9_-]{1,255}$` is 400 `bad_user_id`. With `AUTH_DISABLED=true` the key is not checked, the client is `local`, and a missing user header means user `local`.

The body is a chat completion plus `job_id` and `thread_id`. The same two values may be sent as `X-Job-Id` and the `THREAD_HEADER` header (`X-Thread-Id`). A non-empty body field wins over the header. An empty body field falls through to the header. The body field `user` is not used.

```bash
curl -sS http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "job_id": "<job_id from the parser>",
    "thread_id": "dialog-1",
    "messages": [{"role": "user", "content": "Какой DSCR в 2030?"}]
  }'
```

`job_id` matches `^[A-Za-z0-9._-]{1,128}$`. `thread_id` matches `^[A-Za-z0-9_-]{1,255}$`. Omit `thread_id` and the agent derives a stable id from the client, the user id and the first user message, even one that holds only a file: `c` plus 32 hex characters of SHA-256. The same opening from the same client and user returns the same id. The response `thread_id` is always the chat id the client sent or the derived one. Inside, a dialog (its lock and its checkpoints) lives under a key built from the client, the user and that chat id, so two users with the same chat id never share a dialog. A later request that includes the assistant reply continues that dialog. Open WebUI sends its chat id in the `X-Thread-Id` header, so a new chat does not share that dialog. A derived id repeats an open pause only when the same question arrives again with no assistant reply. Omit `job_id` and the graph starts with the state "Книга не открыта." (no book open); the model decides whether to call `list_books` or `open_book`. When the question names an `.xlsx`, `.xlsm` or `.xls` file, code opens it through `open_book`, searching only the books of that user (see "The user's book registry"): one match opens the book, several are answered as their names separated by commas, none is `Книга не найдена.`; the user's own book that is not built yet (the parser job is `queued` or `running`) is `Книга ещё собирается.` The agent does not pause or ask for the name again: the next message on the same `thread_id` is an ordinary new turn.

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
  "warnings": [],
  "assumptions": [],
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
| `user_required` | 400 |
| `bad_user_id` | 400 |
| `unauthorized` | 401 |
| `bad_job_id` | 400 |
| `thread_busy` | 409 |
| `job_mismatch` | 409 |
| `upstream_unavailable` | 503 |

The last message must be `user`. `content` is a string, or a list of parts whose `text` fields are joined.

A book that is still building is a normal 200. The assistant text is `Книга ещё собирается.` and `satisfactory` is false. An unknown job id is `Книга не найдена.`, also 200. The user has no book to choose from: `У вас пока нет книг.` A network error, a timeout, or an HTTP 5xx from the parser or the model is 503 `upstream_unavailable`. The parser client waits 15 seconds (`PARSER_TIMEOUT_SEC`). The model client waits 60 seconds (`LLM_TIMEOUT_SEC`).

`gaps` names what failed. Examples: `report_not_ready`, `not_found`, `number:…`, `cell:…`, `scale:…`, `precedent`, `compare_sides`, `schema`, `clarify`. A citation carries `row_key`, `period_id`, `cell`, and when present `value` and `value_status` (`cached`, `empty`, `zero_explicit`, `not_applicable`). `steps` records the search and the observation calls of the turn.

`warnings` carries the analysis service warnings for a metric: `{"source": "fas", "metric", "code", "message"}` (a warning about another compared book also has its `job_id`); `{"source": "agent", "metric", "code": "units_unchecked", "message": null}` when money is compared across books whose currency the service does not report. For example `dscr_reported` when the book's own DSCR row is shown because the variant was not computed. `assumptions` lists what the agent took on itself: `metric_chosen` (the model picked the metric, not the user), `period_all` (no period named, all computed periods shown), `path_single_option` (the router had one path to offer and took it). Both are empty on a new turn and are not part of the number check.

## Chat clients

Open WebUI and LibreChat call the agent as an OpenAI-compatible chat server. The base URL is the `/v1` root: `http://127.0.0.1:8090/v1` from the host, or `http://host.docker.internal:8090/v1` from a chat container. The API key is the client key (`CLIENT_KEY_OPENWEBUI` or `CLIENT_KEY_LIBRECHAT`), and the chat must send the user id in the `USER_HEADER` header (`X-User-Id`).

The settings below were checked against the source of upstream Open WebUI 0.9.5 and LibreChat v0.8.8-rc1. A customized Open WebUI build may differ.

Open WebUI: Admin → Connections → OpenAI. Use that URL, Provider Default, and the key from `CLIENT_KEY_OPENWEBUI`; it goes out as `Authorization: Bearer`. After Verify Connection succeeds, Model IDs can stay empty, or set `finance-context-agent`. Leave conversation titles on another model. A title request to this agent is a question about the book. The user and chat ids reach the agent in one of two ways:

- In the connection's Headers field (JSON). Open WebUI fills the placeholders on every request:

  ```json
  {"X-User-Id": "{{USER_ID}}", "X-Thread-Id": "{{CHAT_ID}}"}
  ```

- Or with `ENABLE_FORWARD_USER_INFO_HEADERS=true` on the Open WebUI server. It then sends `X-OpenWebUI-User-Id` and `X-OpenWebUI-Chat-Id` (plus the user's name, email, and role) to every OpenAI connection. Set `USER_HEADER=X-OpenWebUI-User-Id` and `THREAD_HEADER=X-OpenWebUI-Chat-Id` on the agent.

LibreChat, in `librechat.yaml`. `headers` placeholders are filled on every request:

```yaml
endpoints:
  custom:
    - name: "Finance"
      apiKey: "<CLIENT_KEY_LIBRECHAT value>"
      baseURL: "http://host.docker.internal:8090/v1"
      headers:
        X-User-Id: "{{LIBRECHAT_USER_ID}}"
        X-Thread-Id: "{{LIBRECHAT_BODY_CONVERSATIONID}}"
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

The server pins the engine and schema to the checkpoint under the dialog lock, scoped by client, user and thread. An older checkpoint without a binding stays on `legacy`. Changing `AGENT_ENGINE` affects dialogs without a stored checkpoint, including after expiry. The request body cannot override this choice. `ANALYST_DIRECT` only affects routing within `legacy`.

Keep `AGENT_ENGINE=legacy` for financial questions. In `v2` a question returns `satisfactory=false` and the gap `v2:analysis_unavailable`. A failure never retries the question with a different engine. To stop assigning new dialogs to v2, set the default back to `legacy` on all replicas. Keep a version that understands both engines running for existing sessions. Conflicting checkpoints or an unsupported binding return HTTP 409 `incompatible_session`.

One run at a time holds a thread. A second request receives 409 `thread_busy` and does not cancel the first. A run that dies releases the thread within 15 minutes (`LOCK_TTL_SEC`).

The new engine lives in `finance_context_agent.agent`. Keep the `v2` setting and existing
checkpoint keys. Its journal records completed turns starting with this release. The internal
scenario API is exercised with a controlled publication reader. The public chat still handles
only intake and status on this engine. See [scenario memory](docs/agent-memory.md),
[internal workbook tools](docs/agent-tools.md), [claim verification](docs/agent-verification.md)
and the [internal analytical loop](docs/agent-loop.md).

## Checks

```bash
uv run ruff check src tests
uv run pytest
```

The suite fakes the parser and the model. `tests/test_redis_checkpoint.py` starts Redis 8 in Docker, pauses a dialog, and resumes it on a new graph pointed at the same Redis. It is skipped when Docker is not installed.

### Live check

Redis, the parser, and LM Studio are already running, and the agent is already listening. `scripts/run.sh` sends HTTP only. The workbook stays on the parser. A question goes out only when `JOB_ID` is set.

```bash
# Against an agent with keys set, export AGENT_CLIENT_KEY=<client key> and AGENT_USER_ID=<user id> first.
# They go out as `Authorization: Bearer` and `X-User-Id`; without them the scripts send no identity (AUTH_DISABLED=true).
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
