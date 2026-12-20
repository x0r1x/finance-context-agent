"""Candidate discovery is separate from permission to read a row."""

from __future__ import annotations

import re

from .data_contract import norm

# Published dimensions only. Titles and label paths may *suggest* a candidate,
# but cannot document the legal perimeter of its observations.
_PERIMETERS = {
    "group": (
        r"консолидированн\w*|consolidated|по группе|for (?:the )?group",
        {"группа", "consolidated"},
    ),
    "plant": (r"по заводу|for (?:the )?plant", {"завод"}),
    "branch": (r"по филиалу|for (?:the )?branch", {"филиал"}),
    "project": (r"по проекту|for (?:the )?project", {"проект"}),
    "standalone": (r"отдельн\w+ отчетност\w*|standalone accounts", {"отдельная"}),
}
_PERIMETER = re.compile(
    r"\b(?:"
    + "|".join(f"(?P<{key}>{pattern})" for key, (pattern, _) in _PERIMETERS.items())
    + r")\b"
)


def observed_perimeter(value):
    value = norm(value)
    for key, (_, aliases) in _PERIMETERS.items():
        if value == key or value in aliases:
            return key
    return None


def requested_perimeters(text):
    result = set()
    text = norm(text)
    for hit in _PERIMETER.finditer(text):
        if re.search(r"\b(?:не|not|except|кроме)\s+$", text[: hit.start()]):
            # A negative condition is not a positive choice of a different source.
            result.add("unsupported")
        else:
            result.add(hit.lastgroup)
    return result


_EXCLUSION = re.compile(r"\b(?:без|исключая|кроме|without|excluding|except)\b")
_INCLUSION = re.compile(r"\b(?:с|со|включая|with|including)\b")


def qualifier_conflict(text, label):
    """Do not let an alternative or a weak match reverse an explicit qualifier."""
    label = norm(label)
    text = norm(text)
    if label and re.search(r"""\b(?:не|not)\s+[«“"']?""" + re.escape(label) + r"(?!\w)", text):
        return True
    marker = _EXCLUSION.search(label) or _INCLUSION.search(label)
    if not marker:
        return False
    base = label[: marker.start()].strip(" (-,")
    if not base:
        return False
    for hit in re.finditer(r"(?<!\w)" + re.escape(base) + r"(?!\w)", text):
        suffix = text[hit.end() :].lstrip(' "(«»,-')
        if re.match(r"(?:не|not)\s+", suffix) and (
            _EXCLUSION.search(suffix) or _INCLUSION.search(suffix)
        ):
            return True
        if _EXCLUSION.match(suffix) or _INCLUSION.match(suffix):
            if _EXCLUSION.match(suffix) and not _EXCLUSION.match(marker[0]):
                return True
            if _INCLUSION.match(suffix) and not _INCLUSION.match(marker[0]):
                return True
    return False


def rank_candidate(row, queries):
    """Only exact full labels are eligible. Token, code and path hits aid refinement."""
    folded = norm(row["label"])
    tokens = set(re.findall(r"\w+", folded))
    path = " ".join(norm(p) for p in row.get("label_path") or [])
    best = 0
    for raw in queries:
        query = norm(raw)
        if not query:
            continue
        subject = norm(_PERIMETER.sub(" ", query)).strip(" ,-")
        if folded in {query, subject}:
            if _EXCLUSION.search(norm(queries[0])) and not _EXCLUSION.search(folded):
                best = max(best, 1)
                continue
            return 3
        terms = set(re.findall(r"\w+", subject))
        if terms and terms <= tokens:
            best = max(best, 2)
        elif (
            len(subject) >= 3
            and (subject in folded or subject in path)
            or query == norm(row.get("row_key"))
            or terms
            and terms <= tokens | set(re.findall(r"\w+", path))
        ):
            best = max(best, 1)
    return best


async def probe_perimeter(parser, job, row, valid_source):
    """Resolve a row only from a complete, consistent set of published witnesses."""
    page = await parser.get_observations(job, row_key=row["row_key"], limit=48)
    obs = page.get("observations") or []
    if page.get("truncated") is not False or not obs:
        return None
    dimensions = set()
    for item in obs:
        if not item.get("period_id") or not valid_source(item, row):
            return None
        dimensions.add(observed_perimeter(item.get("perimeter")))
    return dimensions.pop() if len(dimensions) == 1 else None
