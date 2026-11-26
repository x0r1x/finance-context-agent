#!/usr/bin/env bash
set -euo pipefail

# Smoke-проверка полного стека (deploy/docker-compose.yml и deploy/docker-compose.override.yml).
# Без аргументов: GET на readiness-проверку парсера, сервиса анализа и агента.
# С путём к .xlsx: дополнительно загружает файл в парсер, ждёт job, загружает его
# в сервис анализа, печатает сводку по книге, затем печатает список моделей агента.
# Использование: scripts/stack-smoke.sh [path/to/book.xlsx]
# Переменные окружения: BUILDER_HOST_PORT (8080), FAS_HOST_PORT (8088), AGENT_HOST_PORT (8090),
#      SMOKE_HOST (127.0.0.1), SMOKE_TIMEOUT_SEC (300, для job и для загрузки),
#      SMOKE_POLL_SEC (2), OUT_DIR, RUN_DIR.
#      AGENT_CLIENT_KEY (ключ клиента, уходит агенту как Authorization: Bearer) и
#      AGENT_USER_ID (уходит как X-User-Id). Без них запрос к агенту идёт без ключа,
#      что работает только при AUTH_DISABLED=true на агенте.
# Парсер загружает книгу в сервис анализа только при статусе succeeded.
# Job со статусом degraded роняет этот скрипт.

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
need_cmds
ensure_run_dir

SMOKE_HOST="${SMOKE_HOST:-127.0.0.1}"
FCB_URL="http://${SMOKE_HOST}:${BUILDER_HOST_PORT:-8080}"
FAS_URL="http://${SMOKE_HOST}:${FAS_HOST_PORT:-8088}"
AGENT_URL="http://${SMOKE_HOST}:${AGENT_HOST_PORT:-8090}"
SMOKE_TIMEOUT_SEC="${SMOKE_TIMEOUT_SEC:-300}"
SMOKE_POLL_SEC="${SMOKE_POLL_SEC:-2}"
# Только метки. FAS не проверяет эти заголовки.
ACTOR_HEADERS=(-H "X-User-Id: stack-smoke" -H "X-Client-Id: stack-smoke")

die() {
  echo "FAIL  $*" >&2
  log_summary "run_dir=${RUN_DIR}"
  exit 1
}

# Использование: fetch URL OUTFILE [curl args...]
# Печатает HTTP-статус. При ошибке соединения curl печатает 000; скрипт при этом не останавливается.
fetch() {
  local url="$1"
  local outfile="$2"
  shift 2
  curl -sS --max-time 60 -o "$outfile" -w "%{http_code}" "$@" "$url" 2>"${outfile}.err" || true
}

# Использование: check_ready NAME URL OUTFILE
check_ready() {
  local name="$1"
  local url="$2"
  local outfile="$3"
  local code
  code="$(fetch "$url" "$outfile")"
  if [[ "$code" == "200" ]]; then
    echo "OK    ${name} ${url}"
    return 0
  fi
  echo "FAIL  ${name} ${url} -> HTTP ${code}" >&2
  return 1
}

fail=0
check_ready "builder " "${FCB_URL}/readyz" "$RUN_DIR/fcb-readyz.json" || fail=1
check_ready "analysis" "${FAS_URL}/health/ready" "$RUN_DIR/fas-ready.json" || fail=1
check_ready "agent   " "${AGENT_URL}/readyz" "$RUN_DIR/agent-readyz.json" || fail=1
if [[ "$fail" -ne 0 ]]; then
  die "a service is not ready. Check: docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.override.yml ps"
fi

xlsx="${1:-}"
if [[ -z "$xlsx" ]]; then
  log_summary "run_dir=${RUN_DIR}"
  echo "OK    readiness only. Pass a .xlsx path to run the full flow."
  exit 0
fi
[[ -f "$xlsx" ]] || die "not a file: ${xlsx}"

deadline=$(( $(date +%s) + SMOKE_TIMEOUT_SEC ))

# 1. Загрузка в парсер. 202 для нового или переиспользованного job.
code="$(fetch "${FCB_URL}/v1/context-jobs" "$RUN_DIR/fcb-upload.json" -F "file=@${xlsx}")"
if [[ "$code" != "200" && "$code" != "202" ]]; then
  die "upload expected HTTP 202, got ${code}: $(head -c 300 "$RUN_DIR/fcb-upload.json" 2>/dev/null)"
fi
job_id="$(json_field "$RUN_DIR/fcb-upload.json" job_id)"
[[ -n "$job_id" ]] || die "upload response has no job_id"
echo "OK    uploaded job_id=${job_id}"

# 2. Опрос job. Статусы: queued, running, затем succeeded, degraded, needs_input или failed.
status=""
while :; do
  code="$(fetch "${FCB_URL}/v1/context-jobs/${job_id}" "$RUN_DIR/fcb-job.json")"
  if [[ "$code" == "200" || "$code" == "202" ]]; then
    status="$(json_field "$RUN_DIR/fcb-job.json" status)"
    stage="$(json_field "$RUN_DIR/fcb-job.json" stage)"
    case "$status" in
      succeeded) break ;;
      queued | running | "") ;;
      *) die "job ${job_id} ended as ${status} (error=$(json_field "$RUN_DIR/fcb-job.json" error))" ;;
    esac
  else
    die "job status expected HTTP 200, got ${code}"
  fi
  [[ "$(date +%s)" -lt "$deadline" ]] || die "job ${job_id} still ${status:-unknown} (stage=${stage:-}) after ${SMOKE_TIMEOUT_SEC}s"
  sleep "$SMOKE_POLL_SEC"
done
echo "OK    builder job succeeded"

# 3. Просим сервис анализа загрузить книгу. 200 с loaded=true или 202 с операцией.
code="$(fetch "${FAS_URL}/v1/books/${job_id}:load" "$RUN_DIR/fas-load.json" -X POST "${ACTOR_HEADERS[@]}")"
case "$code" in
  200)
    [[ "$(json_field "$RUN_DIR/fas-load.json" loaded)" == "true" ]] \
      || die "load answered 200 but loaded=false (builder not succeeded or unreachable from the analysis service)"
    ;;
  202)
    op_id="$(json_field "$RUN_DIR/fas-load.json" id)"
    [[ -n "$op_id" ]] || die "load answered 202 without an operation id"
    while :; do
      # wait_ms ограничен на сервере значением OPERATION_WAIT_MAX_MS (по умолчанию 30000).
      code="$(fetch "${FAS_URL}/v1/operations/${op_id}?wait_ms=10000" "$RUN_DIR/fas-op.json" "${ACTOR_HEADERS[@]}")"
      [[ "$code" == "200" ]] || die "operation ${op_id} expected HTTP 200, got ${code}"
      op_status="$(json_field "$RUN_DIR/fas-op.json" status)"
      case "$op_status" in
        succeeded) break ;;
        failed | cancelled) die "load operation ${op_id} ${op_status} (error=$(json_field "$RUN_DIR/fas-op.json" error))" ;;
      esac
      [[ "$(date +%s)" -lt "$deadline" ]] || die "load operation ${op_id} still ${op_status} after ${SMOKE_TIMEOUT_SEC}s"
    done
    ;;
  *) die "load expected HTTP 200 or 202, got ${code}: $(head -c 300 "$RUN_DIR/fas-load.json" 2>/dev/null)" ;;
esac
echo "OK    analysis service load finished"

# 4. Чтение книги. 202 здесь значит, что идёт другая операция; ждём так же, как выше.
while :; do
  code="$(fetch "${FAS_URL}/v1/books/${job_id}" "$RUN_DIR/fas-book.json" "${ACTOR_HEADERS[@]}")"
  [[ "$code" == "200" || "$code" == "202" ]] || die "book read expected HTTP 200, got ${code}"
  [[ "$code" == "200" ]] && break
  [[ "$(date +%s)" -lt "$deadline" ]] || die "book ${job_id} still not readable after ${SMOKE_TIMEOUT_SEC}s"
  sleep "$SMOKE_POLL_SEC"
done
[[ "$(json_field "$RUN_DIR/fas-book.json" loaded)" == "true" ]] || die "book ${job_id} is not loaded in the analysis service"
echo "OK    book job_id=${job_id} loaded=true build_key=$(json_field "$RUN_DIR/fas-book.json" build_key)" \
  "state_seq=$(json_field "$RUN_DIR/fas-book.json" state_seq)" \
  "builds=$(json_field "$RUN_DIR/fas-book.json" build_count)" \
  "coverage=$(json_field "$RUN_DIR/fas-book.json" coverage_summary.status)"

# 5. Список моделей агента.
agent_auth_args
code="$(fetch "${AGENT_URL}/v1/models" "$RUN_DIR/agent-models.json" ${AGENT_AUTH_ARGS[@]+"${AGENT_AUTH_ARGS[@]}"})"
[[ "$code" == "200" ]] || die "agent /v1/models expected HTTP 200, got ${code}"
echo "OK    agent models: $("$PYTHON" -c '
import json, sys
print(", ".join(m.get("id", "") for m in json.load(open(sys.argv[1], encoding="utf-8")).get("data", [])))
' "$RUN_DIR/agent-models.json")"

log_summary "run_dir=${RUN_DIR}"
echo "OK    stack smoke passed. job_id=${job_id}"
