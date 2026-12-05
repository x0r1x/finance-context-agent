"""Рейтинг строк в вопросе: «самые большие статьи расходов», «топ-5 статей» (фаза 6в, шаг 7).

Рейтинга строк по значениям нет ни в сервисе анализа, ни в парсере: чтобы упорядочить статьи,
нужно прочитать значения всех строк раздела, а список строк раздела не называет вопрос. Ответ
честно говорит, что рейтинга нет (gap ``ranking_rows_unsupported``), и ничего не вызывает.
Рейтинг периодов («самый большой год») — не здесь: это экстремум ряда, ``aggregates``
(``KIND_ARGMAX``). Слова — закрытый список языковых операторов (docs/architecture.md §8).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from finance_context_agent.parts import operator_text

RANKING_ROWS_GAP = "ranking_rows_unsupported"
RANKING_ROWS_NOTE = (
    "Рейтинга строк по значениям нет: для него нужно прочитать значения всех строк раздела, "
    "а такого чтения у меня нет, и список я не составлял. Назовите конкретные строки, и я "
    "покажу их значения."
)
_SUPERLATIVE = (
    r"(?:самы\w+|самая|самое|наибольш\w*|наименьш\w*|крупнейш\w*|biggest|largest|smallest|"
    r"(?:топ|top)[\s-]?\d*(?!\w))"
)
_ROW_NOUN = r"(?:стат(?:ьи|ей|ья|ью)|строк\w*|позици\w*|lines?|items?|rows?)"
_RANKING_ROWS = re.compile(
    rf"(?<!\w){_SUPERLATIVE}(?:\s+\w+){{0,2}}?\s+{_ROW_NOUN}(?!\w)", re.IGNORECASE
)


def wants_rows_ranking(question: str, labels: Iterable[str] = ()) -> bool:
    """В вопросе просят упорядочить строки по значению. Подписи строк (``labels``) не считаются."""
    return bool(_RANKING_ROWS.search(operator_text(question, labels)))
