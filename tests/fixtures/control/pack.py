"""Контрольные книги: разбор парсером <-> чистая книга и отличия от неё (<язык>.json.gz).

Как пересобрать (РАБОТА - пустой каталог вне репозитория, пути от корня репозитория):

1. Книги xlsx и черновик ожиданий (openpyxl в зависимости проекта не добавляем):
   ``uv run --with openpyxl python tests/fixtures/control/faults.py РАБОТА``
2. Пересчёт LibreOffice и разбор парсером, в контейнере образа парсера (его репозиторий,
   ``deploy/Dockerfile``), собранного из свежего main: старый образ даёт разбор без части
   полей. ОБРАЗ - имя собранного образа:
   ``cp tests/fixtures/control/parse.sh РАБОТА/``
   ``docker run --rm -v РАБОТА:/w --entrypoint bash ОБРАЗ /w/parse.sh``
3. Упаковка с проверкой, что каждая книга восстанавливается без потерь:
   ``uv run python tests/fixtures/control/pack.py РАБОТА``

Ожидания (``expected.json``) правятся руками: шаг 1 только кладёт в ``РАБОТА/draft.json``
то, что насчитано по формулам самой книги, без кода агента.
"""

import copy
import gzip
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
LANGS = ("ru", "en")
# Свои у каждого запуска парсера или пути к его файлам: проверки их не читают.
DROP = {
    "context": [
        ("meta", "job_id"),
        ("meta", "content_sha256"),
        ("meta", "source_filename"),
        ("graph", "artifact"),
        ("graph", "cell_edges"),
        ("graph", "index"),
    ],
    "graph": [("job_id",), ("artifacts",), ("contract",)],
}


def strip(kind, doc):
    for *path, last in DROP[kind]:
        node = doc
        for key in path:
            node = node[key]
        node.pop(last, None)
    return doc


def diff(old, new, path=()):
    """Отличия new от old: [путь, значение] - заменить, [путь] - удалить."""
    if type(old) is type(new):
        if isinstance(old, dict):
            out = [[[*path, k]] for k in old if k not in new]
            for k, v in new.items():
                out += diff(old[k], v, (*path, k)) if k in old else [[[*path, k], v]]
            return out
        if isinstance(old, list) and len(old) == len(new):
            return [x for i, v in enumerate(new) for x in diff(old[i], v, (*path, i))]
        if old == new:
            return []
    return [[list(path), new]]


def patch(doc, changes):
    doc = copy.deepcopy(doc)
    for (*path, last), *value in changes:
        node = doc
        for key in path:
            node = node[key]
        if value:
            node[last] = copy.deepcopy(value[0])
        else:
            del node[last]
    return doc


def unpack(data):
    """Чистая книга и отличия -> {код: {"context": ..., "graph": ...}}, чистая - "clean"."""
    clean = data["clean"]
    books = {code: {k: patch(clean[k], ch[k]) for k in clean} for code, ch in data["books"].items()}
    return {"clean": clean, **books}


def load():
    """{имя книги: {"context": ..., "graph": ...}} для всех книг обоих языков."""
    books = {}
    for lang in LANGS:
        with gzip.open(HERE / f"{lang}.json.gz", "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        books.update({f"{lang}_{code}": book for code, book in unpack(data).items()})
    return books


def parsed(work, name):
    out = work / "out" / name
    return {
        kind: strip(kind, json.loads((out / kind / f"{kind}.json").read_text("utf-8")))
        for kind in DROP
    }


def fresh_books(work):
    """Имена книг из ``in``; разбор в ``out`` обязан быть у каждой и быть новее самой книги."""
    books = {p.stem: p for p in (work / "in").glob("*.xlsx")}
    parses = {p.name for p in (work / "out").iterdir() if p.is_dir()}
    # Парсер мог упасть, уже создав каталог книги.
    done = {n for n in parses if all((work / "out" / n / k / f"{k}.json").exists() for k in DROP)}
    stale = [
        name
        for name in done & set(books)
        for kind in DROP
        if (work / "out" / name / kind / f"{kind}.json").stat().st_mtime
        < books[name].stat().st_mtime
    ]
    if not books or parses != set(books) or done != parses or stale:
        sys.exit(
            f"{work / 'out'} не от этих книг: без разбора {sorted(set(books) - done)}, "
            f"лишние {sorted(parses - set(books))}, старее книги {sorted(set(stale))}. "
            "Удалить out и повторить шаг 2."
        )
    return sorted(books)


def main(work):
    names = fresh_books(work)
    packed = {}
    for lang in LANGS:
        clean = parsed(work, f"{lang}_clean")
        books, source = {}, {"clean": clean}
        for name in names:
            if name.startswith(f"{lang}_") and name != f"{lang}_clean":
                book = source[name[3:]] = parsed(work, name)
                books[name[3:]] = {k: diff(clean[k], book[k]) for k in DROP}
        text = json.dumps({"clean": clean, "books": books}, ensure_ascii=False, sort_keys=True)
        rebuilt = unpack(json.loads(text))
        bad = [code for code in source if rebuilt.get(code) != source[code]]
        if bad or len(rebuilt) != len(source):
            sys.exit(f"{lang}: не восстановились {bad}; файлы не записаны")
        # mtime=0: одинаковые данные дают одинаковые байты.
        packed[lang] = gzip.compress(text.encode("utf-8"), mtime=0)
    for lang, data in packed.items():
        (HERE / f"{lang}.json.gz").write_bytes(data)
    print("books", len(names), "bytes", sum(map(len, packed.values())))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
