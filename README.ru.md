# finance-context-agent

[English](README.md) · **Русский**

Сервис отвечает на финансовый вопрос по уже собранной книге finance-context-builder.

Книга денежных потоков не помещается в контекст модели. Этот сервис отвечает на один финансовый вопрос по книге, которую уже разобрал [finance-context-builder](https://github.com/x0r1x/finance-context-builder). Он забирает паспорт джобы и оси периодов, ищет строки по подписи и отдаёт модели только наблюдения этих строк. Число в ответе — строка кэша Excel. Каждое такое число совпадает со значением цитаты или с её `period_id`. Пустая ячейка и ячейка `not_applicable` остаются пустыми.

Вопросы, которые агент задаёт человеку, написаны по-русски: промпты русские.

## Содержание

- [Откуда берётся книга](#откуда-берётся-книга)
- [Что должно быть запущено](#что-должно-быть-запущено)
- [Переменные](#переменные)
- [Локальный запуск](#локальный-запуск)
- [Docker](#docker)
- [Весь стек](#весь-стек)
- [Вопрос](#вопрос)
- [HTTP API](#http-api)
- [Чаты](#чаты)
- [Когда ответ принят](#когда-ответ-принят)
- [Сессии](#сессии)
- [Проверка](#проверка)
- [Живая проверка](#живая-проверка)

## Откуда берётся книга

Excel разбирает finance-context-builder. Загрузка идёт в парсер, `POST /v1/context-jobs`: агент либо получает `job_id` готовой джобы, либо сам загружает файл, прикреплённый к сообщению (см. «Приём файлов из чата»). Вопрос о строке ходит к парсеру по HTTP. Модель выбирает `search_rows` (подписи без кэша), `read_cells` (кэш, формула и прямые входы), `book_brief` (сырые итоги разделов) или `data_quality` (исключённые строки, строки-проверки, предупреждения кэша, итоги сопоставления). Файл модели не отправляется. `graph.json` остаётся у парсера. Формулы остаются теми строками, которые закэшировал Excel. Этот репозиторий не импортирует пакет `finance_context`.

Строка, которой парсер не нашёл концепт, всё равно находится по подписи. Её `concept_id` пустой.

### Реестр книг пользователя

`list_books` и `open_book` показывают пользователю только его книги, чужие не показываются никогда. Кто чья книга, агент помнит в своём Redis (база 0, без TTL):

- `reg:user:{client}:{user_id}` — ZSET, член `job_id`, score — unix-время последнего использования;
- `reg:entry:{client}:{user_id}:{job_id}` — HASH с полями `added_at` (ставится один раз) и `last_used_at`.

Книга попадает в реестр, когда пользователь прислал её `job_id` (поле тела или `X-Job-Id`), и когда её открыл `open_book`; повторное использование только обновляет время. Существование джобы в парсере при записи не проверяется. `list_books` отдаёт пересечение реестра пользователя с готовыми (`succeeded`) джобами парсера, последняя использованная первой; `open_book` ищет имя файла только среди них. Один `user_id` у разных клиентов (`openwebui`, `librechat`, `local`) — разные владельцы. Если книг нет, ответ `У вас пока нет книг. Прикрепите файл Excel к сообщению.`. Недоступный Redis при записи в реестр — 503 `upstream_unavailable`.

### Приём файлов из чата

Пользователь прикрепляет Excel к сообщению, агент загружает его в парсер (`POST /v1/context-jobs`, поле `file`) и записывает книгу в реестр владельца. Берутся только файлы из последнего сообщения пользователя, и только `.xlsx`, `.xlsm`, `.xls` (как у парсера); остальные вложения молча пропускаются. Тег `<attached_files>…</attached_files>` вырезается из текста всех сообщений, поэтому в вопрос и в историю для модели он не попадает. Сообщение без текста допустимо, если в нём есть хотя бы одно Excel-вложение, которое агент вправе взять: тогда граф не запускается, а ответ — `Книга {имя} загружена. Что хотите узнать?` (при других исходах тексты те же, что ниже). Без такого вложения пустой текст — 400 `user_message_required`.

- **LibreChat**. Байты файла приходят только в режиме «Upload to Provider». Файл приходит в самом сообщении, частью `{"type":"file","file":{"filename","file_data":"data:…;base64,…"}}`. Такая часть разбирается у любого клиента. Неверный base64 или значение без `data:…;base64,` — ответ пользователю, не 500.
- **Open WebUI**. В тексте только ссылка `<file id=".." name=".."/>`; в Open WebUI 0.9.5 id файла лежит в атрибуте `url` (голый id), агент берёт `id`, а если его нет, то `url`; значение, которое не похоже на id (`data:…`, путь), пропускается. Тег добавляется не всегда: в Open WebUI 0.9.5 (`backend/open_webui/utils/middleware.py`) только когда у модели агента в Open WebUI `function_calling` равен `native` и встроенные инструменты не выключены (`capabilities.builtin_tools`, по умолчанию включены). Это требование к настройке модели агента в Open WebUI. Текст файла Open WebUI по умолчанию вынимает и подмешивает в запрос в любом режиме (`chat_completion_files_handler`, пока у модели не выключено `capabilities.file_context`); без `native` агент получает только этот текст, без формул и без самого xlsx. `file_context` у модели агента лучше выключить. Тег разбирается, только если клиент `openwebui` (или `local` при `AUTH_DISABLED=true`). Агент берёт файл служебным ключом: `GET {OPENWEBUI_BASE_URL}/api/v1/files/{id}` с `Authorization: Bearer {OPENWEBUI_API_KEY}`, затем `…/content`. Сначала сверяется `user_id` владельца файла с пользователем запроса; чужой файл не скачивается. Нет адреса или ключа, ответ 403/404 или чужой владелец — один и тот же ответ пользователю. Сеть и ответы 5xx — 503 `upstream_unavailable`.
- **Один файл.** Чат переключается на эту книгу (в отличие от явного `job_id`, здесь нет 409 `job_mismatch`), если ход не стоит на паузе. Агент ждёт конечного статуса джобы (`succeeded`, `degraded`, `failed`) до `INTAKE_WAIT_SEC`, опрашивая `GET /v1/context-jobs/{id}` каждые `INTAKE_POLL_SEC`. `succeeded` — вопрос из сообщения отвечается на этой книге. `failed` или `degraded` — `Парсер не смог разобрать {имя}.` Не успела — `Книга {имя} собирается. Спросите о ней через минуту.` (книга уже в реестре и привязана к чату).
- **Несколько файлов.** Все загружаются и попадают в реестр, чат не переключается, ответ `Загрузил книги: a.xlsx, b.xlsx. Какую открыть?`; дальше работает `open_book` по реестру.
- **Ошибки парсера.** 4xx парсера (`unsupported_media_type`, `empty_file`, `file_too_large` и т. п.) — ответ `Парсер не принял файл {имя}: {код}.` 5xx и сбой сети — 503 `upstream_unavailable`.

`job_id` у парсера — хеш содержимого: повторная загрузка того же файла даёт ту же книгу.

## Что должно быть запущено

- Python 3.12+ и [uv](https://docs.astral.sh/uv/), либо Docker.
- finance-context-builder на `http://127.0.0.1:8080`, джоба в статусе `succeeded`.
- OpenAI-совместимая модель на `http://127.0.0.1:1234/v1`. Ожидаемый сервер — LM Studio на хосте.
- Gemma на этом адресе пишет ответ и вызывает инструменты. CLM на `RANKER_BASE_URL` на каждом ходе выбирает `books` или `other`, затем говорит Gemma. Саммари с именем файла — этот выбор, затем код вызывает `open_book` и `book_brief`, затем Gemma без инструментов. Вопрос о строке идёт в лексический поиск и, если подписей несколько, ещё в один выбор CLM. Ошибка CLM не блокирует вопрос о книге.
- Redis 8 для снимков диалога. `docker compose` поднимает для агента собственный Redis. Процессу на хосте нужен Redis, доступный по `REDIS_URL`.

## Переменные

| Переменная | По умолчанию | Смысл |
| --- | --- | --- |
| `PARSER_BASE_URL` | `http://127.0.0.1:8080` | Парсер. Внутри контейнера loopback-хост переписывается на `host.docker.internal`. Путь `/v1` к базе не дописывается |
| `PARSER_TIMEOUT_SEC` | `15` | Таймаут HTTP парсера, секунды. Больше 0 |
| `LLM_BASE_URL` | `http://127.0.0.1:1234/v1` | Модель. Внутри контейнера loopback-хост переписывается на `host.docker.internal` |
| `LLM_API_KEY` | пусто | Уходит как `Authorization: Bearer …`, если ключ задан |
| `LLM_MODEL` | `local` | Имя модели в запросе к серверу LLM |
| `LLM_TIMEOUT_SEC` | `60` | Таймаут HTTP модели, секунды. Больше 0 |
| `LLM_TEMPERATURE` | `0` | Температура выборки, от 0 до 2 |
| `RANKER_BASE_URL` | `http://127.0.0.1:8700/v1/systemone` | Выбор CLM. Внутри контейнера loopback-хост переписывается на `host.docker.internal`. Путь сохраняется. Каждый ход выбирает `books` или `other`. Несколько подписей или имён файлов спрашивают его ещё раз |
| `RANKER_API_KEY` | пусто | Уходит как `Authorization: Bearer …`, если задан |
| `RANKER_MODEL` | `clm-latest` | Имя модели в запросе ранкера |
| `CLIENT_KEY_OPENWEBUI` | пусто | Ключ клиента Open WebUI. Запрос с `Authorization: Bearer <ключ>` считается запросом этого клиента. Пустой ключ не принимается никогда |
| `CLIENT_KEY_LIBRECHAT` | пусто | Ключ клиента LibreChat, правило то же |
| `AUTH_DISABLED` | `false` | `true` отключает проверку ключа: клиент `local`, а без заголовка пользователя пользователь `local`. Только для локальной отладки. Если ключей нет и значение `false`, все запросы к `/v1/chat/completions` и `/v1/models` получают 401 |
| `USER_HEADER` | `X-User-Id` | Заголовок с id пользователя |
| `THREAD_HEADER` | `X-Thread-Id` | Заголовок с id чата |
| `OPENWEBUI_BASE_URL` | пусто | Адрес Open WebUI для скачивания файлов из чата. Внутри контейнера loopback-хост переписывается на `host.docker.internal`. Пусто: файлы Open WebUI не берутся |
| `OPENWEBUI_API_KEY` | пусто | Служебный ключ Open WebUI (`Authorization: Bearer …`). Пусто: файлы Open WebUI не берутся |
| `INTAKE_WAIT_SEC` | `60` | Сколько секунд ждать готовности загруженной книги. Не меньше 0 |
| `INTAKE_POLL_SEC` | `2` | Как часто спрашивать у парсера статус ждущей джобы, секунды. Больше 0 |
| `REDIS_URL` | `redis://localhost:6379/0` | Снимки диалогов. Незаданный в Compose `REDIS_URL` — `redis://:devpassword@agent-redis:6379/0`; пароль меняет переменная оболочки `REDIS_PASSWORD` |
| `HOST` | `0.0.0.0` | Адрес процесса. Compose всегда ставит `0.0.0.0` |
| `PORT` | `8090` | Порт процесса |
| `CHECKPOINT_TTL_MINUTES` | `1440` | Время жизни снимка без обращений, не меньше 1 минуты |
| `CHECKPOINT_REFRESH_ON_READ` | `true` | Чтение треда сдвигает этот срок |
| `LOCK_TTL_SEC` | `900` | Сколько мёртвый запуск держит тред, не меньше 1 секунды |
| `RECURSION_LIMIT` | `40` | Потолок шагов LangGraph на один вызов, не меньше 1 |
| `CONTENT_BUDGET` | `4` | Содержательные шаги, после которых новый пробел закрывает ход, не меньше 1 |
| `CLARIFY_BUDGET` | `2` | Уточнения, после которых ход закрывается, не меньше 1 |
| `OBSERVATION_CAP` | `48` | Наблюдения одного ответа, от 1 до 48 |
| `CATALOG_SEARCH_LIMIT` | `32` | Попаданий каталога на одну фразу, от 1 до 100 |
| `PRECEDENT_DEPTH` | `2` | Глубина прецедентов, от 0 до 3 |
| `DEPENDENT_DEPTH` | `2` | Глубина зависимых строк для вопроса о влиянии, от 1 до 3 |
| `MAX_DEPENDENT_ROWS` | `4` | Зависимых строк для вопроса о влиянии, от 1 до 8 |
| `DEPENDENT_OBSERVATION_LIMIT` | `8` | Наблюдений на одну зависимую строку, от 1 до 48 |
| `LANGGRAPH_STRICT_MSGPACK` | `true` | Строгая сериализация снимка |

Скопируйте `.env.example` в `.env`, чтобы заменить значение по умолчанию. `uv run` и Compose читают этот файл. Для Compose файл необязателен. Пустое значение оставляет дефолт. Значение из файла заменяет дефолт. Число вне диапазона из таблицы останавливает процесс при старте. Переменные процесса важнее `.env`. В Compose `REDIS_URL` и `REDIS_PASSWORD` берутся из оболочки, а не из этого файла; незаданный `REDIS_URL` — `redis://:devpassword@agent-redis:6379/0`. Внутри контейнера петлевые хосты парсера, модели и ранкера становятся `host.docker.internal`.

Публичное поле `model` в ответе всегда `finance-context-agent`. `LLM_MODEL` — только имя, которое уходит на сервер модели.

## Локальный запуск

```bash
uv sync
uv run finance-context-agent
```

`uv sync` создаёт `.venv` по `uv.lock`. `uv run` берёт это окружение.

```bash
curl -s http://127.0.0.1:8090/healthz
curl -s http://127.0.0.1:8090/readyz
```

`GET /healthz` — живость процесса: `{"status":"ok"}`. `GET /readyz` отвечает 200, когда Redis отвечает на `PING` и собственный `/readyz` парсера тоже отвечает. Иначе 503:

```json
{"status": "unavailable", "redis": false, "parser": true}
```

Схема роутов также открыта в [Swagger UI](http://127.0.0.1:8090/docs).

## Docker

Парсер и LM Studio остаются на хосте. Compose запускает агента и его собственный Redis. Файлы лежат в `deploy/`.

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

API опубликован на `127.0.0.1:8090`; порт хоста меняет `AGENT_HOST_PORT`. Процесс в контейнере всегда слушает 8090. Redis (`agent-redis`) остаётся в сети compose, порт 6379 наружу не публикуется. Пароль `devpassword` — локальный дефолт; его меняет переменная оболочки `REDIS_PASSWORD`. Парсер и сервер модели должны слушать gateway хоста: контейнер ходит на `host.docker.internal`. Настройки агента берутся из `.env` в корне репозитория. Для подстановки `${...}` Compose этот файл не читает, поэтому `REDIS_URL` и `REDIS_PASSWORD` из него в контейнере не действуют. Чтобы направить агента на другой Redis, задайте `REDIS_URL` в оболочке (или передайте `--env-file .env`).

## Весь стек

`deploy/docker-compose.yml` вместе с `deploy/docker-compose.override.yml` собирает и запускает весь проект: finance-context-builder, finance-analysis-service, этого агента, два Redis и один MinIO. Проект Compose называется `finance-context-agent`. Модели (LLM, CLM, embedding, rerank) остаются снаружи; стек только указывает на них.

| Сервис | Порт хоста | Примечания |
| --- | --- | --- |
| `finance-context` (парсер) | `127.0.0.1:8080` | Redis, база 0 |
| `finance-analysis` | `127.0.0.1:8088` | Redis, база 1. Воркер и планировщик работают внутри контейнера |
| `agent` | `127.0.0.1:8090` | Свой Redis `agent-redis`, база 0, порт не публикуется. Ходит только в парсер |
| `redis` | `127.0.0.1:6379` | Пароль `REDIS_PASSWORD` (по умолчанию `devpassword`). У Redis агента тот же пароль |
| `minio` | `127.0.0.1:9000`, консоль `9001` | Бакет `finance-context`, регион `ap-northeast-1`, пользователь и пароль `minioadmin` |

Каждый сервис читает свои настройки. Агент читает `.env` этого репозитория. Парсер и сервис анализа читают `.env` из своих checkout; файл override заменяет только адреса контейнерной сети (Redis, MinIO, адрес парсера). Порты хоста задаются переменными оболочки: `AGENT_HOST_PORT` (8090), `BUILDER_HOST_PORT` (8080), `FAS_HOST_PORT` (8088), `REDIS_HOST_PORT` (6379), `MINIO_HOST_PORT` (9000), `MINIO_CONSOLE_HOST_PORT` (9001), `CLM_HOST_PORT` (8700). `REDIS_PASSWORD`, `MINIO_ROOT_USER` и `MINIO_ROOT_PASSWORD` — тоже переменные оболочки.

Парсер и сервис анализа собираются из соседних checkout: склонируйте `finance-context-builder` и `finance-analysis-service` рядом с этим репозиторием. Переменные оболочки `FCB_CONTEXT` и `FAS_CONTEXT` меняют эти пути; относительный путь считается от `deploy/`. По умолчанию `../../finance-context-builder` и `../../finance-analysis-service`. Git URL в роли контекста не работает в Docker Desktop for Windows (Compose 5.0.2): buildx bake читает его как путь к файлу. Клонируйте репозитории рядом.

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml up -d --build --wait
scripts/stack-smoke.sh path/to/book.xlsx
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml down
```

`stack-smoke.sh` проверяет готовность трёх сервисов. С путём к `.xlsx` он ещё загружает книгу в парсер, ждёт задачу, загружает её в сервис анализа, печатает одну строку со сводкой книги и печатает `GET /v1/models` агента. `SMOKE_TIMEOUT_SEC` (по умолчанию 300) ограничивает каждое ожидание. Задача должна закончиться как `succeeded`; сервис анализа не загружает `degraded`.

Без банковских моделей можно включить профиль `local-models`: сервис `clm` эмулирует модель выбора CLM поверх Ollama на хосте (по умолчанию `gpt-oss:20b`; это заглушка для разработки, не банковский CLM). Сервис `clm` читает `.env` этого репозитория (`OLLAMA_BASE_URL`, `CLM_EMULATOR_*`; см. `.env.example`; `OLLAMA_BASE_URL` — адрес для контейнера, `host.docker.internal`); подробности в `deploy/clm-emulator/README.md`. Сервис анализа сопоставляет строки, только если задана модель embedding или rerank; подойдёт `bge-m3` в Ollama (`ollama pull bge-m3`). Первый запрос к холодной модели ждёт, пока Ollama загрузит её с диска: у `gpt-oss:20b` это заняло 84–163 с. Агент по умолчанию ждёт 60 с (`LLM_TIMEOUT_SEC`, `RANKER_TIMEOUT_SEC`), сервис анализа — ещё меньше (embed 2 с, CLM 10 с). Если клиент отключился раньше, Ollama прерывает загрузку, и следующий запрос начинает её заново. Поэтому примеры ниже поднимают таймауты.

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml --profile local-models up -d --build --wait
```

В `.env` этого репозитория:

```bash
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_MODEL=gpt-oss:20b
RANKER_BASE_URL=http://clm:8700/v1/systemone
LLM_TIMEOUT_SEC=300
RANKER_TIMEOUT_SEC=300
```

В `.env` сервиса анализа (настройки его моделей живут там, под его именами):

```bash
CLM_BASE_URL=http://clm:8700/v1/systemone
CLM_MODEL=clm-emulator
CLM_TIMEOUT_SEC=120
EMBED_BASE_URL=http://host.docker.internal:11434
EMBED_MODEL=bge-m3
EMBED_TIMEOUT_SEC=60
```

`down -v` удаляет и тома (Redis, MinIO, данные парсера, данные сервиса анализа). Не запускайте одновременно собственные локальные Compose-файлы парсера и сервиса анализа: они публикуют те же порты хоста.

## Вопрос

`POST /v1/chat/completions` и `GET /v1/models` требуют `Authorization: Bearer <ключ клиента>` (`CLIENT_KEY_OPENWEBUI`, `CLIENT_KEY_LIBRECHAT`); подошедший ключ называет клиента. Нет ключа или ключ неверный — 401 `unauthorized`; так же отвечает агент всем, если ни один ключ не задан и `AUTH_DISABLED` выключен. `/healthz` и `/readyz` ключа не требуют. Запросу к чату нужен ещё id пользователя в заголовке `USER_HEADER` (`X-User-Id`): нет заголовка — 400 `user_required`, значение не по `^[A-Za-z0-9_-]{1,255}$` — 400 `bad_user_id`. При `AUTH_DISABLED=true` ключ не проверяется, клиент `local`, а без заголовка пользователя пользователь `local`.

Тело — chat completion плюс `job_id` и `thread_id`. Те же два значения можно передать заголовками `X-Job-Id` и `THREAD_HEADER` (`X-Thread-Id`). Непустое поле тела важнее заголовка. Пустое поле тела уступает заголовку. Поле тела `user` не используется.

```bash
curl -sS http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "job_id": "<job_id парсера>",
    "thread_id": "dialog-1",
    "messages": [{"role": "user", "content": "Какой DSCR в 2030?"}]
  }'
```

`job_id` совпадает с `^[A-Za-z0-9._-]{1,128}$`. `thread_id` совпадает с `^[A-Za-z0-9_-]{1,255}$`. Без `thread_id` агент выводит устойчивый id из клиента, id пользователя и первого сообщения пользователя: `c` и 32 hex-символа SHA-256. То же открытие от того же клиента и пользователя даёт тот же id. В ответе `thread_id` всегда тот id чата, что прислал клиент, или выведенный. Внутри диалог (блокировка и чекпоинты) живёт под ключом из клиента, пользователя и этого id чата, поэтому два пользователя с одним id чата диалог не делят. Поздний запрос, в котором уже есть ответ ассистента, продолжает этот диалог. Open WebUI присылает id чата заголовком `X-Thread-Id`, поэтому новый чат этот диалог не делит. Выведенный id повторяет открытую паузу, только если тот же вопрос пришёл снова и ответа ассистента в истории ещё нет. Без `job_id` граф начинает с состоянием «Книга не открыта.», и модель сама решает, звать ли `list_books` или `open_book`. Если в вопросе названо имя файла `.xlsx`, книгу открывает код через `open_book`, и ищет он только среди книг этого пользователя (см. «Реестр книг пользователя»): одно совпадение открывает книгу, несколько — ответом идут их имена через запятую, ни одного — `Книга не найдена.` Агент не ставит паузу и не переспрашивает имя: следующее сообщение на том же `thread_id` — обычный новый ход.

Готовый ответ выглядит так. `id` и `created` меняются.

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

`finish_reason` всегда `stop`. Текст пишет модель, она же выбирает инструмент. Следующее сообщение на том же `thread_id` — новый ход: открытая книга остаётся, результаты инструментов прошлого хода нет. Вопрос вроде `А почему?` заставляет модель снова вызвать `read_cells`. Другой `job_id` на треде, где книга уже выбрана, даёт 409 `job_mismatch`. Поле `awaiting_user` остаётся в ответе и ложно: граф не ставит паузу.

Несколько строк `search_rows` возвращает без значений. Модель спрашивает словами, какая нужна, и в следующем ходе вызывает `read_cells` с выбранным `row_key`. Пустой поиск — «не нашёл», а не утверждение, что строки нет. `data_quality` отдаёт исключения, предупреждения кэша, строки-проверки, масштаб и итоги сопоставления. Посчитанное число — результат `calculate`, у которого каждое имя есть ячейка, прочитанная в этом ходе.

`stream: true` дожидается конца хода и отвечает `text/event-stream`: один chunk, в `delta.content` весь текст паузы или ответа, второй chunk с пустым `delta` и `finish_reason` `stop`, затем строка `data: [DONE]`. Переносы текста остаются внутри JSON. Это не потоковая выдача токенов модели. `stream: false` — JSON выше. Запрос, который не дошёл до хода, по-прежнему возвращает `{"error": "<code>"}`, в том числе при `stream: true`. Поле `model` в запросе игнорируется. Заголовок `Authorization` игнорируется.

## HTTP API

- `GET /healthz` — живость процесса.
- `GET /readyz` — Redis и парсер. 503, если недоступен любой из них.
- `GET /v1/models` — одна модель с id `finance-context-agent`.
- `POST /v1/chat/completions` — один ход или продолжение паузы.

Тело ошибки всегда `{"error": "<code>"}`.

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

Последнее сообщение — `user`. `content` — строка или список частей, у которых склеиваются поля `text`.

Книга, которая ещё собирается, — обычный ответ 200. Текст ассистента: `Книга ещё собирается.`, `satisfactory` ложно. Неизвестный id джобы — `Книга не найдена.`, тоже 200. У пользователя нет книг для выбора: `У вас пока нет книг.` Сеть, таймаут или HTTP 5xx парсера или модели — 503 `upstream_unavailable`. Клиент парсера ждёт 15 секунд (`PARSER_TIMEOUT_SEC`). Клиент модели ждёт 60 секунд (`LLM_TIMEOUT_SEC`).

`gaps` называет, что не сошлось. Примеры: `report_not_ready`, `not_found`, `number:…`, `cell:…`, `scale:…`, `precedent`, `compare_sides`, `schema`, `clarify`. Цитата несёт `row_key`, `period_id`, `cell` и, когда они есть, `value` и `value_status` (`cached`, `empty`, `zero_explicit`, `not_applicable`). `steps` записывает поиск и вызовы наблюдений этого хода.

## Чаты

Open WebUI и LibreChat вызывают агента как сервер Chat Completions. Базовый URL — корень `/v1`: с хоста `http://127.0.0.1:8090/v1`, из контейнера чата к опубликованному порту `http://host.docker.internal:8090/v1`. Ключ API — это ключ клиента (`CLIENT_KEY_OPENWEBUI` или `CLIENT_KEY_LIBRECHAT`), а чат должен слать id пользователя в заголовке `USER_HEADER` (`X-User-Id`).

Настройки ниже сверены с исходниками Open WebUI 0.9.5 (upstream) и LibreChat v0.8.8-rc1. В доработанной сборке Open WebUI они могут отличаться.

Open WebUI: Admin → Connections → OpenAI. Тот же URL, Provider Default, ключ из `CLIENT_KEY_OPENWEBUI`, он уходит как `Authorization: Bearer`. После успешного Verify Connection поле Model IDs можно оставить пустым или вписать `finance-context-agent`. Заголовки диалогов оставьте на другой модели: просьба о заголовке для этого агента — вопрос по книге. Id пользователя и чата доходят до агента одним из двух способов:

- В поле Headers подключения (JSON). Open WebUI подставляет значения в каждый запрос:

  ```json
  {"X-User-Id": "{{USER_ID}}", "X-Thread-Id": "{{CHAT_ID}}"}
  ```

- Или переменной `ENABLE_FORWARD_USER_INFO_HEADERS=true` на сервере Open WebUI. Тогда он шлёт во все OpenAI-подключения `X-OpenWebUI-User-Id` и `X-OpenWebUI-Chat-Id`, а также имя, почту и роль пользователя. На агенте в этом случае задайте `USER_HEADER=X-OpenWebUI-User-Id` и `THREAD_HEADER=X-OpenWebUI-Chat-Id`.

LibreChat, в `librechat.yaml`. Подстановки в `headers` заполняются в каждом запросе:

```yaml
endpoints:
  custom:
    - name: "Finance"
      apiKey: "<значение CLIENT_KEY_LIBRECHAT>"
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

`titleConvo: false` оставляет имя диалога в LibreChat. Иначе отдельный запрос заголовка открывает ещё один ход агента.

## Когда ответ принят

`satisfactory` истинен, когда каждое число в тексте — значение кэша этого хода, число формулы или прямого входа, `period_id`, результат `calculate` этого хода или целый литерал этого выражения, и при наличии числа опубликована цитата ячейки. Итог обзора без цитаты ячейки не делает ход удовлетворительным. Масштаб, отличный от 1, называется; если модель его пропустила, к фразе дописывается слово масштаба из наблюдения.

Число, которого ход не подтверждает, заменяется на `Подтверждённого числа в срезе нет.` Вопрос «почему», «из чего», «как считается», «какая формула» или `why`, если у наблюдения есть текст формулы или прямой вход, цитирует этот текст или ячейку входа.

Приветствие — один выбор CLM между `books` и `other`, затем один чат Gemma. Саммари с именем файла — этот выбор, затем `open_book` и `book_brief` в коде, затем Gemma без инструментов. Вопрос о строке идёт в лексический поиск и, если подписей несколько, ещё в один выбор CLM. Строка без названного периода читается по всей оси. `OBSERVATION_CAP` ограничивает только модельный `read_cells`. Обрезанный ряд помечен в результате инструмента.

## Сессии

Один `thread_id` — один диалог. Треды не делят цитаты и выбранную книгу. Все реплики агента читают один Redis, поэтому другой процесс продолжает диалог. Снимок живёт сутки простоя (`CHECKPOINT_TTL_MINUTES`), и срок сдвигается при чтении треда (`CHECKPOINT_REFRESH_ON_READ`). Памяти между тредами нет.

Тред держит один запуск. Второй запрос получает 409 `thread_busy` и первый не отменяет. Запуск, который умер, отпускает тред в течение 15 минут (`LOCK_TTL_SEC`).

## Проверка

```bash
uv run ruff check src tests
uv run pytest
```

Набор подставляет парсер и модель. `tests/test_redis_checkpoint.py` поднимает Redis 8 в Docker, ставит диалог на паузу и продолжает его новым графом на том же Redis. Тест пропускается, если Docker не установлен.

### Живая проверка

Redis, парсер и LM Studio уже запущены, агент уже слушает порт. `scripts/run.sh` только шлёт HTTP. Книга остаётся на парсере. Вопрос уходит, только если задан `JOB_ID`.

```bash
# Для агента с ключами сначала задайте AGENT_CLIENT_KEY=<ключ клиента> и AGENT_USER_ID=<id пользователя>.
# Они уходят как `Authorization: Bearer` и `X-User-Id`; без них скрипты не шлют идентичность (AUTH_DISABLED=true).
bash scripts/run.sh
JOB_ID=<job_id парсера> bash scripts/run.sh 'Какой DSCR в 2030?'
THREAD_ID=<thread_id из summary.txt> JOB_ID=<job_id парсера> bash scripts/ask.sh 'Наблюдённый'
```

`bash scripts/run.sh` проверяет `GET /healthz`, `GET /readyz` (отвечают и Redis, и парсер) и ответы 400, которые возвращаются до блокировки и до модели: `messages_required`, `last_message_not_user`, `user_message_required`, `bad_thread_id` и `bad_job_id` из тела и из `X-Job-Id`.

Вопрос пишет `completion.json`. Проверка требует HTTP 200, `object` `chat.completion`, `model` `finance-context-agent` и `finish_reason` `stop`. `awaiting_user: true` — успешная проверка. Текст ассистента — это пауза, а `satisfactory` остаётся за книгой и моделью. Третья команда шлёт следующее сообщение пользователя на этот `thread_id`. Сервер сам решает, продолжение это паузы или новый ход.

Каталог прогона — `out/<timestamp>/`:

```text
healthz.json  readyz.json  summary.txt
error-messages.json  error-role.json  error-empty.json
error-thread.json  error-job.json  error-header-job.json
ask.json  completion.json
```

Рядом с каждым ответом об ошибке лежит запрос, который его породил (`*.request.json`). `ask.json` и `completion.json` пишутся, только если задан `JOB_ID`. Можно переопределить `BASE_URL` (по умолчанию `http://127.0.0.1:8090`), `OUT_DIR` (по умолчанию `./out`), `RUN_DIR`, `THREAD_ID`, `QUESTION` и `CHAT_TIMEOUT_SEC` (по умолчанию 180, один POST). Таймаут клиента не останавливает ход. Тред остаётся занят до `LOCK_TTL_SEC` (по умолчанию 900).
