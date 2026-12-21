"""Question shape and a grounded book summary."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable
from typing import Any, Literal

from finance_context_agent.intake import EXCEL_EXTENSIONS

_SUMMARY_WORDS = ("саммари", "обзор", "пересказ")
# Одно правило имени книги для поиска в вопросе и для is_book_list. Расширения те же, что берёт
# приём файлов. Длинное раньше короткого: иначе ``.xls`` обрежет ``.xlsx``.
_EXCEL_NAME = re.compile(
    r"\S+(?:"
    + "|".join(re.escape(ext) for ext in sorted(EXCEL_EXTENSIONS, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_GREETINGS = (
    "привет",
    "здравствуйте",
    "здравствуй",
    "добрый день",
    "добрый вечер",
    "доброе утро",
    "спасибо",
    "hello",
    "hi",
)
_LIST_WORDS = ("книг", "файл", "эксел", "документ")
_LIST_ASKS = ("какие", "список", "покажи", "перечисл", "есть")
_SUMMARY_KEYS = ("first", "last", "minimum", "maximum", "n")


def is_summary(question: str) -> bool:
    folded = question.casefold()
    return any(word in folded for word in _SUMMARY_WORDS)


def book_key(name: str) -> str:
    """Имя книги для сравнения: регистр и пробелы одинаковы, ``_`` — граница слов, как пробел.

    Единственная нормализация имени: ею приводят обе стороны сравнения (имя из вопроса и имя из
    списка книг).
    """
    return " ".join(name.replace("_", " ").casefold().split())


def xlsx_names(question: str) -> list[str]:
    """Все имена файлов Excel в вопросе: порядок как в тексте, без повторов (без учёта регистра)."""
    names: dict[str, str] = {}
    for found in _EXCEL_NAME.finditer(question):
        names.setdefault(found.group(0).casefold(), found.group(0))
    return list(names.values())


def without_file_names(question: str) -> str:
    """Вопрос без имён файлов Excel: год или «Q1» в имени книги не период и не вопрос о нём."""
    return _EXCEL_NAME.sub(" ", question)


def first_xlsx(question: str) -> str:
    names = xlsx_names(question)
    return names[0] if names else ""


def is_greeting(question: str) -> bool:
    folded = " ".join(question.casefold().split())
    if is_summary(question) or len(folded) > 40:
        return False
    head = folded.strip("!.,?… ")
    if head in _GREETINGS:
        return True
    return any(head.startswith(f"{word} ") for word in _GREETINGS)


def is_book_list(question: str) -> bool:
    folded = question.casefold()
    if _EXCEL_NAME.search(folded):
        return False
    if not any(word in folded for word in _LIST_WORDS):
        return False
    return any(word in folded for word in _LIST_ASKS)


_LIVE = frozenset({"mapped", "abstained"})
_QUESTION_MARK = "?!."
_PARENS = re.compile(r"\([^()]*\)")


def labels_named(
    question: str,
    rows: list[dict[str, Any]],
    roles: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Live rows named in the question. A header or a sheet narrows those rows."""
    folded = " ".join(question.casefold().split())
    options = _phrase_roles(folded, rows)
    chosen_role = _chosen_roles(options, roles)
    label_hits = _drop_covered(folded, _label_hits(folded, rows))
    needles = [needle for _row, needle, _start in label_hits]
    header_phrases = [phrase for phrase, choices in options.items() if "header" in choices]
    header_places = _uncovered(
        folded,
        _placed(folded, header_phrases),
        [*needles, *header_phrases],
    )
    foreign = _foreign_headers(options, header_places, label_hits)
    dual = (
        phrase
        for phrase, choices in options.items()
        if "header" in choices and "label" in choices
    )
    given = roles or {}
    sections = _uncovered(folded, _placed(folded, dual), needles)
    if foreign:
        sections = [item for item in sections if given.get(item[0]) == "header"]
    sections = [item for item in sections if given.get(item[0]) != "label"]
    sheet_phrases = [
        phrase
        for phrase, choices in options.items()
        if "sheet" in choices and chosen_role.get(phrase) != "header"
    ]
    sheets = _uncovered(
        folded,
        _placed(folded, sheet_phrases),
        [*needles, *sheet_phrases],
    )
    picked: list[dict[str, Any]] = []
    if label_hits:
        picked.extend(
            row
            for row, needle, start in label_hits
            if _near(row, start, foreign, "path")
            and _near(row, start, sheets, "sheet")
            and not _locator_hit(needle, foreign, label_hits)
        )
    elif header_places:
        picked.extend(_section_rows(rows, header_places, sheets))
    if sections:
        picked.extend(_section_rows(rows, sections, sheets))
    return _unique(rows, picked)


_STEM = 5


def _stems(text: str) -> set[str]:
    """Основы слов (первые пять знаков): «порога» и «порог» — одна основа."""
    return {word[:_STEM] for word in re.findall(r"[^\W_]+", text.casefold()) if len(word) >= 3}


def _candidate_words(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return set(re.findall(r"[^\W_]+", folded))


def _form_hit(word: str, words: set[str], ru_prefixes: set[str], short_ru: set[str]) -> bool:
    if word in words:
        return True
    if len(word) < 3 or not all("а" <= c <= "я" for c in word):
        return False
    # shortcut: общий префикс из 3–4 букв допускает разные окончания, но не подтверждает
    # строку и не ловит нерегулярные формы вроде «человек/люди». Если замер покажет
    # системные пропуски таких форм, заменяем эвристику проверенной лемматизацией.
    if len(word) <= 4:
        return word[:3] in ru_prefixes
    return word[:4] in ru_prefixes or word[:3] in short_ru


def confirmed_label_span(text: str, label: str) -> tuple[int, int] | None:
    """Отрезок уже выбранной подписи с теми же основами по порядку, не выбор строки.

    shortcut: общий префикс может совпасть; применяем только к одной непрерывной
    подписи источника, не к непроверенному кандидату из каталога.
    """
    tokens = list(re.finditer(r"[^\W_]+", text))
    words = re.findall(r"[^\W_]+", label.casefold())
    if sum(len(word) >= _STEM for word in words) < 2:
        return None
    pattern = [word[:_STEM] for word in words]
    spans = [
        (tokens[i].start(), tokens[i + len(words) - 1].end())
        for i in range(len(tokens) - len(words) + 1)
        if [m[0].casefold()[:_STEM] for m in tokens[i:i + len(words)]] == pattern
        and not re.search(r"[;.!?\n]", text[tokens[i].start():tokens[i + len(words) - 1].end()])
    ]
    return spans[0] if len(spans) == 1 else None


def rows_for_phrase(
    phrase: str,
    rows: list[dict[str, Any]],
    *,
    candidate_mode: Literal["all", "complete"] | None = None,
    confirmed_subject: str = "",
    prefer_longest: bool = True,
) -> list[dict[str, Any]]:
    """Строки, чья подпись целиком названа фразой с любыми падежами («ниже порога полного
    покрытия» — строка «Порог полного покрытия»). Подпись из двух основ и больше (одно слово
    называет что угодно); из совпавших берутся самые длинные подписи. В режиме кандидатов
    возвращаются все лексические подсказки для CLM, включая более короткие совпадения."""
    if candidate_mode:
        # Для меню не отбрасываем короткую подпись из-за соседней длинной. Подсказка по
        # одному слову допустима только для однословной подписи; CLM всё равно её проверит.
        def vocabulary(text: str) -> tuple[set[str], set[str], set[str]]:
            words = _candidate_words(text)
            russian = {w for w in words if len(w) >= 3 and all("а" <= c <= "я" for c in w)}
            prefixes = {word[:n] for word in russian for n in (3, 4)}
            return words, prefixes, {word[:3] for word in russian if len(word) <= 4}

        current = vocabulary(phrase)
        combined = vocabulary(f"{phrase} {confirmed_subject}") if confirmed_subject else current
        by_word = [
            (word, vocabulary(word))
            for word in _candidate_words(f"{phrase} {confirmed_subject}")
        ]
        matches = []
        for row in rows:
            if not isinstance(row, dict) or row.get("hidden") is True or not _value_row(row):
                continue
            own = _candidate_words(str(row.get("label") or ""))
            # Цифры и короткие коды различают полные подписи (1/10, A/B).
            # Для первичного отбора достаточно общих слов семейства, без угадывания кода.
            checked = own
            if candidate_mode == "all":
                checked = {w for w in own if len(w) >= 2 and not w.isdecimal()} or own
            # Прошлый предмет только дополняет новое совпадение, не заменяет его.
            if confirmed_subject and not any(_form_hit(w, *current) for w in checked):
                continue
            hits = sum(_form_hit(w, *combined) for w in checked)
            if candidate_mode == "all":
                # Одно слово вопроса подтверждает одно слово подписи: «про» не даёт двух
                # совпадений у «Продажи продукта».
                sources = {q for w in checked for q, voc in by_word if _form_hit(w, *voc)}
                hits = min(hits, len(sources))
            required = len(checked) if candidate_mode == "complete" else min(2, len(checked))
            if checked and hits >= required:
                matches.append(row)
        return matches
    wanted = _stems(phrase)
    found: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True or not _value_row(row):
            continue
        own = _stems(str(row.get("label") or ""))
        if len(own) >= 2 and own <= wanted:
            found.append((len(own), row))
    if not found:
        return []
    if not prefer_longest:
        return _unique(rows, [row for _size, row in found])
    top = max(size for size, _row in found)
    return _unique(rows, [row for size, row in found if size == top])


# Дробь - до трёх цифр целой части и до двух после знака: «2411,2412» - два номера, а не дробь.
_TOKEN = re.compile(r"(?<!\d)\d{1,3}[.,]\d{1,2}(?!\d)|\w+")
_NUMBER = re.compile(r"\d{1,3}[.,]\d{1,2}|\d+")


def _tokens(text: str) -> list[str]:
    """Слова подписи и вопроса; дробь «1,5» - одно слово, а не «1» и «5»."""
    return _TOKEN.findall(text)


def _same_word(word: str, own: str) -> bool:
    if re.search(r"\d", word + own):
        return word == own  # «2412» и «2411» - разные имена, а не окончания
    # Общая основа учитывает оба слова: «долг» - не начало «долгосрочный», а «долгосрочного» и
    # «долгосрочный» - одно слово (окончание до трёх букв).
    common = len(os.path.commonprefix([word, own]))
    return word == own or common >= max(
        3, min(len(word), len(own)) - 2, max(len(word), len(own)) - 3,
    )


def _places(words: list[str], own: list[str], same: Callable[[str, str], bool]) -> list[range]:
    """Где слова подписи стоят в вопросе подряд."""
    return [
        range(at, at + len(own)) for at in range(len(words) - len(own) + 1)
        if own and all(map(same, words[at:at + len(own)], own))
    ]


def _label_words(row: dict[str, Any]) -> list[str]:
    return _tokens(_label_core(str(row.get("label") or "")))


def _exact_places(
    words: list[str], named: list[dict[str, Any]],
    same: Callable[[str, str], bool] = str.__eq__,
) -> list[tuple[range, list[str]]]:
    """Места подписей, названных дословно (или ``same``); место внутри более длинной подписи не
    считается."""
    taken: list[tuple[range, list[str]]] = []
    for own in sorted({tuple(_label_words(row)) for row in named}, key=len, reverse=True):
        taken += [
            (place, list(own)) for place in _places(words, list(own), same)
            if not any(set(place) & set(other) for other, _ in taken)
        ]
    return taken


def rows_in_other_case(
    question: str, rows: list[dict[str, Any]], named: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Строки, чью подпись вопрос склоняет («чистую прибыль»), кроме названных дословно (``named``).

    Только кандидаты: слова подписи идут подряд и отличаются окончанием, решает вызывающий. Длинная
    подпись побеждает вложенную и тогда, когда вложенная стоит в вопросе дословно: «прибыль»
    внутри «чистую прибыль» - не отдельная строка (``rows_inside``).
    """
    words = _tokens(_plain(question))
    exact = [place for place, _ in _exact_places(words, named)]
    found = [
        (place, row) for row in rows
        if row.get("hidden") is not True and _value_row(row)
        for place in _places(words, _label_words(row), _same_word)
        if all(
            not set(place) & set(other) or set(other) < set(place) for other in exact
        )
    ]
    return _unique(rows, [
        row for place, row in found
        if not any(len(other) > len(place) and set(place) <= set(other) for other, _ in found)
    ])


def rows_inside(
    question: str, named: list[dict[str, Any]], label: str
) -> list[dict[str, Any]]:
    """Названные строки, чья подпись стоит в вопросе только внутри склонённой подписи ``label``."""
    words = _tokens(_plain(question))
    outer = _places(words, _label_words({"label": label}), _same_word)
    inside: dict[tuple[str, ...], bool] = {}
    # Строка, выбранная по смыслу, может стоять в вопросе в другом падеже («наценку»).
    for place, own in _exact_places(words, named, _same_word):
        within = any(set(place) < set(other) for other in outer)
        inside[tuple(own)] = inside.get(tuple(own), True) and within
    return [row for row in named if inside.get(tuple(_label_words(row)))]


def numbers_absent(question: str, rows: list[dict[str, Any]]) -> list[str]:
    """«Транш 2412», когда в книге есть только «Транш 2411»: имя названо, а такой строки нет.

    Совпали все слова подписи, кроме номера, и место не занято другой подписью книги. Год и доля
    года - период вопроса, а не имя.
    """
    words = _tokens(_plain(question))
    labels = [(row, own) for row in rows if (own := _label_words(row))]
    numbered = [
        (row, own) for row, own in labels
        if len(own) > 1 and any(word.isdigit() for word in own)
        and not all(word.isdigit() for word in own)
    ]

    def alike(word: str, own: str) -> bool:
        if _NUMBER.fullmatch(word) and own.isdigit():
            return not re.fullmatch(r"(?:19|20)\d{2}", word)
        return _same_word(word, own)

    absent: dict[str, None] = {}
    for row, own in numbered:
        for place in _places(words, own, alike):
            asked = words[place.start:place.stop]
            if any(
                set(place) & set(other)
                for _row, known in labels for other in _places(words, known, _same_word)
                if len(known) >= len(own)
            ) or re.search(r"(?<!\w)(?:квартал|кв|полугоди|месяц|мес|год|лет)", " ".join(asked)):
                continue
            shown = _tokens(str(row.get("label") or ""))
            absent[" ".join(
                word if _NUMBER.fullmatch(word) else own_word
                for word, own_word in zip(asked, shown, strict=False)
            )] = None
    return list(absent)


def rows_labeled(rows: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    """Живые строки с этой подписью: выбор человека в меню «показатель или строка».

    Те же строки, что ``labels_named`` берёт по названию подписи (``_label_hits``): не скрытые и
    со значениями. Подпись приходит из меню явным полем, поэтому поиск по словам не нужен.
    """
    wanted = label.strip()
    return [
        row
        for row in rows
        if isinstance(row, dict)
        and row.get("hidden") is not True
        and _value_row(row)
        and str(row.get("label") or "").strip() == wanted
    ]


def _foreign_headers(
    options: dict[str, set[str]],
    places: list[tuple[str, int]],
    hits: list[tuple[dict[str, Any], str, int]],
) -> list[tuple[str, int]]:
    needles = [needle for _row, needle, _start in hits]
    foreign: list[tuple[str, int]] = []
    for phrase, start in places:
        if "header" not in options.get(phrase, ()):
            continue
        covered = any(
            len(needle) > len(phrase) and _bounded_phrase(needle, phrase) for needle in needles
        )
        if covered:
            continue
        others = [
            row
            for row, needle, _start in hits
            if needle != phrase and not _bounded_phrase(needle, phrase)
        ]
        if not others:
            continue
        named_as_label = phrase in needles
        under = any(_path_has_core(row, {phrase}) for row in others)
        if not named_as_label or under:
            foreign.append((phrase, start))
    return foreign


def _locator_hit(
    needle: str,
    foreign: list[tuple[str, int]],
    hits: list[tuple[dict[str, Any], str, int]],
) -> bool:
    if needle not in {phrase for phrase, _start in foreign}:
        return False
    return any(
        other != needle and _path_has_core(row, {needle}) for row, other, _start in hits
    )


_LABEL_WORDS = frozenset(
    {
        "лейбл",
        "лейбла",
        "лейбле",
        "лейблу",
        "лейблом",
        "лейблы",
        "лейблов",
        "лейблам",
        "лейблами",
        "лейблах",
        "подпись",
        "подписи",
        "подписью",
        "подписей",
        "подписям",
        "подписями",
        "подписях",
        "label",
        "labels",
    }
)
_HEADER_WORDS = frozenset(
    {
        "хедер",
        "хедера",
        "хедере",
        "хедеру",
        "хедером",
        "хедеры",
        "хедеров",
        "хедерам",
        "хедерами",
        "хедерах",
        "раздел",
        "раздела",
        "разделе",
        "разделу",
        "разделом",
        "разделы",
        "разделов",
        "разделам",
        "разделами",
        "разделах",
        "заголовок",
        "заголовка",
        "заголовке",
        "заголовку",
        "заголовком",
        "заголовки",
        "заголовков",
        "заголовкам",
        "заголовками",
        "заголовках",
        "header",
        "headers",
        "section",
        "sections",
    }
)


def explicit_roles(question: str, rows: list[dict[str, Any]]) -> dict[str, str]:
    """Role words sitting against an exact header and the same full label."""
    found: dict[str, str] = {}
    for phrase in _exact_duals(question, rows):
        role = _role_beside(question, phrase)
        if role:
            found[phrase] = role
    return found


def dual_phrases(question: str, rows: list[dict[str, Any]]) -> list[str]:
    """Full labels that are also headers while the prompt names neither role."""
    folded = " ".join(question.casefold().split())
    pending = [
        phrase
        for phrase in _exact_duals(question, rows)
        if _role_beside(question, phrase) is None and not _longer_label(folded, rows, phrase)
    ]
    if not pending:
        return []
    chosen = labels_named(question, rows)
    return [phrase for phrase in pending if not _settled_on_another_row(question, chosen, phrase)]


def dual_clarification(question: str, rows: list[dict[str, Any]]) -> str:
    """Ask when a full label is also a header and the prompt names neither role."""
    return "\n".join(
        _dual_line(_display_name(phrase, rows), _dual_sheet(phrase, rows))
        for phrase in dual_phrases(question, rows)
    )


def dual_options(question: str, rows: list[dict[str, Any]], phrase: str) -> list[dict[str, str]]:
    """Два пункта меню: вопрос с вписанной ролью. Роль не читается обратно - пусто."""
    name = _display_name(phrase, rows)
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    options = []
    for role, word, note in (
        ("label", "лейбл", "строка со значениями"), ("header", "хедер", "раздел целиком"),
    ):
        asked = re.sub(
            rf"(?<!\w)([«\"“]?)({words})(?!\w)", rf"{word} \1\2", question, flags=re.IGNORECASE
        )
        if _role_beside(asked, phrase) != role:
            return []
        options.append(
            {"value": role, "label": f"{word} {name}", "note": note, "question": asked}
        )
    return options


def _exact_duals(question: str, rows: list[dict[str, Any]]) -> list[str]:
    folded = " ".join(question.casefold().split())
    headings: set[str] = set()
    labels: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True:
            continue
        name = _plain(str(row.get("label") or ""))
        if len(name) < 3:
            continue
        if _is_heading(row):
            headings.add(name)
        elif _value_row(row):
            labels.add(name)
    found = [name for name in headings if name in labels and _bounded_phrase(folded, name)]
    found.sort(key=lambda name: _at(folded, name) or 0)
    return found


def _longer_label(folded: str, rows: list[dict[str, Any]], phrase: str) -> bool:
    longer: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or not _value_row(row):
            continue
        full = _plain(str(row.get("label") or ""))
        if len(full) <= len(phrase) or full == phrase or full in seen:
            continue
        if not _bounded_phrase(folded, full) or not _bounded_phrase(full, phrase):
            continue
        seen.add(full)
        longer.append(full)
    return bool(longer) and not _remains(folded, phrase, longer)


def _settled_on_another_row(
    question: str, chosen: list[dict[str, Any]], phrase: str
) -> bool:
    """A longer named child was kept, without this dual's fact or its other children."""
    if not chosen:
        return False
    folded = " ".join(question.casefold().split())
    named_longer = False
    for row in chosen:
        if not isinstance(row, dict) or not _value_row(row):
            continue
        full = _plain(str(row.get("label") or ""))
        if full == phrase:
            return False
        if not _path_has_core(row, {phrase}):
            continue
        if len(full) > len(phrase) and _bounded_phrase(folded, full):
            named_longer = True
            continue
        return False
    return named_longer


def _role_beside(question: str, phrase: str) -> str | None:
    folded = " ".join(question.casefold().split())
    seen: set[str] = set()
    cursor = 0
    while phrase and cursor <= len(folded):
        found = folded.find(phrase, cursor)
        if found < 0:
            break
        end = found + len(phrase)
        before = found == 0 or not folded[found - 1].isalnum()
        after = end == len(folded) or not folded[end].isalnum()
        if before and after:
            for word in (_word_before(folded, found), _word_after(folded, end)):
                if word in _LABEL_WORDS:
                    seen.add("label")
                elif word in _HEADER_WORDS:
                    seen.add("header")
        cursor = found + 1
    if len(seen) == 1:
        return next(iter(seen))
    return None


def _word_before(text: str, index: int) -> str:
    head = text[:index].rstrip(" \t")
    while head and not head[-1].isalnum():
        head = head[:-1]
    end = len(head)
    start = end
    while start > 0 and head[start - 1].isalnum():
        start -= 1
    return head[start:end]


def _word_after(text: str, index: int) -> str:
    tail = text[index:].lstrip(" \t")
    if not tail or not tail[0].isalnum():
        return ""
    end = 0
    while end < len(tail) and tail[end].isalnum():
        end += 1
    return tail[:end]


def _display_name(phrase: str, rows: list[dict[str, Any]]) -> str:
    for row in rows:
        if not isinstance(row, dict) or not _is_heading(row):
            continue
        if _plain(str(row.get("label") or "")) == phrase:
            return " ".join(str(row.get("label") or "").split())
    return phrase


def _dual_sheet(phrase: str, rows: list[dict[str, Any]]) -> str:
    found: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True:
            continue
        if _plain(str(row.get("label") or "")) != phrase:
            continue
        if not _is_heading(row) and not _value_row(row):
            continue
        sheet = " ".join(str(row.get("sheet") or "").split())
        plain = _plain(sheet)
        if not plain or plain in seen:
            continue
        seen.add(plain)
        found.append(sheet)
    if len(found) == 1:
        return found[0]
    return ""


def dual_head(phrase: str, rows: list[dict[str, Any]]) -> str:
    sheet = _dual_sheet(phrase, rows)
    place = f" на листе {sheet}" if sheet else ""
    return f"{_display_name(phrase, rows)} есть и у заголовка раздела, и у строки{place}."


def _dual_line(name: str, sheet: str) -> str:
    place = f" на листе {sheet}" if sheet else ""
    return (
        f"{name} есть и у заголовка раздела, и у строки{place}. "
        f"Напишите «лейбл {name}» или «хедер {name}»."
    )


def ambiguous_phrases(question: str, rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Catalog phrases in the question that can be a header, a sheet, or a label."""
    folded = " ".join(question.casefold().split())
    roles = _phrase_roles(folded, rows)
    return {phrase: options for phrase, options in roles.items() if len(options) > 1}


def _phrase_roles(folded: str, rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}

    def add(phrase: str, role: str) -> None:
        if len(phrase) >= 3 and _bounded_phrase(folded, phrase):
            found.setdefault(phrase, set()).add(role)

    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True:
            continue
        add(_plain(str(row.get("sheet") or "")), "sheet")
        core = _label_core(str(row.get("label") or ""))
        full = _plain(str(row.get("label") or ""))
        if _is_heading(row):
            add(core, "header")
        elif _value_row(row):
            add(full, "label")
            add(core, "label")
        for item in row.get("label_path") or []:
            add(_label_core(str(item or "")), "header")
    return found


def _chosen_roles(
    options: dict[str, set[str]], roles: dict[str, str] | None
) -> dict[str, str]:
    decided: dict[str, str] = {}
    given = roles or {}
    for phrase, choices in options.items():
        asked = given.get(phrase)
        if asked in choices:
            decided[phrase] = asked
        elif len(choices) == 1:
            decided[phrase] = next(iter(choices))
        elif "label" in choices:
            decided[phrase] = "label"
    return decided


def _label_hits(
    folded: str, rows: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], str, int]]:
    hits: list[tuple[dict[str, Any], str, int]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True or not _value_row(row):
            continue
        needle = _needle(folded, str(row.get("label") or ""))
        if not needle:
            continue
        start = _at(folded, needle)
        if start is None:
            continue
        hits.append((row, needle, start))
    return hits


def _needle(folded: str, label: str) -> str:
    full = _plain(label)
    core = _label_core(label)
    if len(full) >= 3 and _bounded_phrase(folded, full):
        return full
    if len(core) >= 3 and _bounded_phrase(folded, core):
        return core
    if core and len(core) < 3 and _question_body(folded) == core:
        return core
    return ""


def _drop_covered(
    folded: str, hits: list[tuple[dict[str, Any], str, int]]
) -> list[tuple[dict[str, Any], str, int]]:
    needles = {needle for _row, needle, _start in hits}
    kept: list[tuple[dict[str, Any], str, int]] = []
    for row, needle, start in hits:
        longer = [
            other
            for other in needles
            if len(other) > len(needle) and _bounded_phrase(other, needle)
        ]
        if longer and not _remains(folded, needle, longer):
            continue
        kept.append((row, needle, start))
    return kept


def _remains(folded: str, needle: str, longer: list[str]) -> bool:
    reduced = folded
    for other in sorted(longer, key=len, reverse=True):
        reduced = reduced.replace(other, " ")
    return _bounded_phrase(" ".join(reduced.split()), needle)


def _uncovered(
    folded: str, places: list[tuple[str, int]], needles: list[str]
) -> list[tuple[str, int]]:
    kept: list[tuple[str, int]] = []
    for phrase, start in places:
        longer = [
            needle
            for needle in needles
            if len(needle) > len(phrase) and _bounded_phrase(needle, phrase)
        ]
        if longer and not _remains(folded, phrase, longer):
            continue
        kept.append((phrase, start))
    return kept


def _placed(folded: str, phrases: Any) -> list[tuple[str, int]]:
    placed: list[tuple[str, int]] = []
    for phrase in phrases:
        start = _at(folded, phrase)
        if start is not None:
            placed.append((phrase, start))
    return placed


def _section_rows(
    rows: list[dict[str, Any]],
    headers: list[tuple[str, int]],
    sheets: list[tuple[str, int]],
) -> list[dict[str, Any]]:
    cores = {phrase for phrase, _start in headers}
    found: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True or not _value_row(row):
            continue
        if not _path_has_core(row, cores):
            continue
        if _near(row, _header_at(row, headers), sheets, "sheet"):
            found.append(row)
    return found


def _header_at(row: dict[str, Any], headers: list[tuple[str, int]]) -> int:
    path = row.get("label_path") or []
    cores = {_label_core(str(item or "")) for item in path} if isinstance(path, list) else set()
    starts = [start for phrase, start in headers if phrase in cores]
    return min(starts) if starts else 0


def _near(row: dict[str, Any], start: int, places: list[tuple[str, int]], kind: str) -> bool:
    if not places:
        return True
    if len({phrase for phrase, _start in places}) == 1:
        phrase = places[0][0]
    else:
        phrase = min(places, key=lambda item: abs(item[1] - start))[0]
    if kind == "sheet":
        return _plain(str(row.get("sheet") or "")) == phrase
    return _path_has_core(row, {phrase})


def _unique(rows: list[dict[str, Any]], picked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted = {id(row) for row in picked}
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or id(row) not in wanted:
            continue
        key = str(row.get("row_key") or "")
        if key in seen:
            continue
        seen.add(key)
        chosen.append(row)
    return chosen


def _plain(text: str) -> str:
    return " ".join(text.casefold().split())


def _at(haystack: str, needle: str) -> int | None:
    if not needle:
        return None
    start = 0
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return None
        end = found + len(needle)
        before = found == 0 or not haystack[found - 1].isalnum()
        after = end == len(haystack) or not haystack[end].isalnum()
        if before and after:
            return found
        start = found + 1


def heading_named(question: str, rows: list[dict[str, Any]]) -> bool:
    """True when a section heading's core is written in the question."""
    return bool(_core_hits(question, rows, value_only=False))


def _core_hits(
    question: str, rows: list[dict[str, Any]], *, value_only: bool
) -> list[tuple[dict[str, Any], str]]:
    folded = " ".join(question.casefold().split())
    body = _question_body(question)
    hits: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True:
            continue
        if value_only and not _value_row(row):
            continue
        if not value_only and not _is_heading(row):
            continue
        core = _label_core(str(row.get("label") or ""))
        if not core:
            continue
        if len(core) < 3:
            if body == core:
                hits.append((row, core))
            continue
        if _bounded_phrase(folded, core):
            hits.append((row, core))
    return hits


def _value_row(row: dict[str, Any]) -> bool:
    if row.get("disposition") == "excluded" or row.get("article_role") == "check":
        return False
    if _is_heading(row):
        return False
    if row.get("disposition") in _LIVE:
        return True
    return row.get("disposition") is None and row.get("kind") == "fact"


def _label_core(label: str) -> str:
    text = " ".join(label.casefold().split())
    previous = ""
    while previous != text:
        previous = text
        text = " ".join(_PARENS.sub(" ", text).split())
    return text


def _question_body(question: str) -> str:
    text = " ".join(question.casefold().split())
    if text.endswith("…"):
        text = text[:-1].strip()
    elif text and text[-1] in _QUESTION_MARK:
        text = text[:-1].strip()
    return text


def _bounded_phrase(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    start = 0
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return False
        end = found + len(needle)
        before = found == 0 or not haystack[found - 1].isalnum()
        after = end == len(haystack) or not haystack[end].isalnum()
        if before and after:
            return True
        start = found + 1


def _path_has_core(row: dict[str, Any], cores: set[str]) -> bool:
    path = row.get("label_path") or []
    if not isinstance(path, list) or not cores:
        return False
    return any(_label_core(str(item or "")) in cores for item in path)


def _is_heading(row: dict[str, Any]) -> bool:
    return row.get("kind") == "abstract" or row.get("disposition") == "header"


_LEAD_KEYS = ("label", "source_filename")


def markdown_table(
    records: list[dict[str, Any]], *, order: list[str] | None = None
) -> str | None:
    """A GFM table when the records are tabular. ``None`` leaves the reply a sentence."""
    rows = [row for row in records if isinstance(row, dict) and row]
    columns = [name for name in order if name] if order is not None else _columns(rows)
    if not rows or not columns:
        return None
    if len(rows) < 2 and len(columns) < 2:
        return None
    header = "| " + " | ".join(_cell(name) for name in columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_cell(row.get(name)) for name in columns) + " |" for row in rows
    ]
    return "\n".join([header, rule, *body])


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        for key in row:
            name = str(key)
            if name not in seen:
                seen.append(name)
    lead = [key for key in _LEAD_KEYS if key in seen]
    return lead + [key for key in seen if key not in lead]


def _cell(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip().replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def summary_text(brief: dict[str, Any]) -> str:
    """Section headings and a table when the rows are tabular. No derived figures."""
    blocks: list[str] = []
    saw_row = False
    for section in brief.get("sections") or []:
        if not isinstance(section, dict):
            continue
        rows = [row for row in (section.get("rows") or []) if isinstance(row, dict)]
        if rows:
            saw_row = True
        block = _section_block(str(section.get("heading") or ""), rows)
        if block:
            blocks.append(block)
    if not saw_row:
        return "В срезе нет строк."
    return "\n\n".join(blocks)


def _section_block(heading: str, rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    title = " ".join(heading.split())
    if title:
        parts.append(f"## {title}")
    table = markdown_table(rows)
    if table:
        if parts:
            parts.append("")
        parts.append(table)
    else:
        parts.extend(_summary_line(row) for row in rows if _summary_line(row))
    return "\n".join(parts)


def _summary_line(row: dict[str, Any]) -> str:
    label = str(row.get("label") or "").strip()
    bits = [
        f"{key} {row.get(key)}"
        for key in _SUMMARY_KEYS
        if row.get(key) is not None and str(row.get(key)).strip() != ""
    ]
    if label and bits:
        return f"{label}: {', '.join(bits)}"
    return label
