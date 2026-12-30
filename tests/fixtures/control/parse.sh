#!/bin/bash
# Шаг 2 из pack.py. В контейнере парсера: пересчёт LibreOffice и разбор книг из /w/in параллельно. Пересчитанные книги - /w/books, разбор - /w/out.
# Сбой любой книги - ненулевой код всего скрипта, остальные книги при этом разбираются.
set -euo pipefail
cd /tmp; shopt -s nullglob; books=(/w/in/"${1:-}"*.xlsx)
[ ${#books[@]} -gt 0 ] || { echo "нет книг /w/in/${1:-}*.xlsx"; exit 2; }
soffice --headless --convert-to xlsx:"Calc MS Excel 2007 XML" --outdir /w/books "${books[@]}" >/tmp/lo.log 2>&1 || { cat /tmp/lo.log; exit 3; }
one() {
  n=$(basename "$1" .xlsx); mkdir -p "/w/out/$n"
  # Разбор и пересчёт прошлого запуска за новый не сойдут.
  rm -f "/w/out/$n/context/context.json" "/w/out/$n/graph/graph.json"
  [ "/w/books/$n.xlsx" -nt "$1" ] || { echo "$n не пересчитана"; return 1; }
  python -c "import sys; from finance_context.cli import app; sys.argv=['x','build',sys.argv[1],'-o',sys.argv[2],'--data-dir',sys.argv[3]]; app()" "/w/books/$n.xlsx" "/w/out/$n" "/tmp/d-$n" >"/w/out/$n.log" 2>&1 || { echo "$n exit $?"; return 1; }
  python -c "import json,sys; print(sys.argv[1], 'ok axes', [a['id'] for a in json.load(open(sys.argv[2]))['axes']])" "$n" "/w/out/$n/context/context.json"
}
export -f one; printf '%s\0' "${books[@]}" | xargs -0 -P 4 -n 1 bash -c 'one "$1"' _
