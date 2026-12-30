#!/bin/bash
# Шаг 2 из pack.py. В контейнере парсера: пересчёт LibreOffice и разбор книг из /w/in параллельно. Пересчитанные книги - /w/books, разбор - /w/out.
cd /tmp; ls /w/in/${1}*.xlsx >/dev/null 2>&1 || exit 2
soffice --headless --convert-to xlsx:"Calc MS Excel 2007 XML" --outdir /w/books /w/in/${1}*.xlsx >/tmp/lo.log 2>&1 || { cat /tmp/lo.log; exit 3; }
one() { n=$(basename "$1" .xlsx); mkdir -p /w/out/$n; python -c "import sys; from finance_context.cli import app; sys.argv=['x','build','/w/books/$n.xlsx','-o','/w/out/$n','--data-dir','/tmp/d-$n']; app()" >/w/out/$n.log 2>&1; echo "$n exit $? axes $(python -c "import json;print([a['id'] for a in json.load(open('/w/out/$n/context/context.json'))['axes']])")"; }
export -f one; ls /w/in/${1}*.xlsx | xargs -P 4 -I{} bash -c 'one {}'
