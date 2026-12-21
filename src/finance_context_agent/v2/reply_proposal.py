"""Bind proposed spans to a live clarification before admitting any new goal."""

import re

from pydantic import Field, model_validator

from .clarification_reply import _CANCEL, apply_reply, change_period, check_prompt, ordinal_number
from .tools.data_contract import Args, Gap, Text, norm
from .tools.period_scope import _YEAR_KEY
from .tools.question_scope import _TITLE
from .tools.scope_request import NEGATION

_JOIN = r"(?:и |and )?(?:еще|также|also|и|and|плюс|plus)"


class Additional(Args):
    quote: str = Field(min_length=1, max_length=2048)
    label: Text


class ReplyProposal(Args):
    prompt_id: str = Field(min_length=1, max_length=80)
    choice: str = Field(max_length=256)
    option_index: int | None = Field(default=None, ge=1)
    additional: Additional | None = None
    replacement: Additional | None = None
    period: str | None = Field(default=None, min_length=1, max_length=128)
    cancel: str | None = Field(default=None, min_length=1, max_length=2048)

    @model_validator(mode="after")
    def one_change(self):
        changes = self.additional, self.replacement, self.period, self.cancel
        if sum(value is not None for value in changes) > 1:
            raise ValueError("conflicting_reply_changes")
        if self.cancel is not None and (self.choice or self.option_index is not None):
            raise ValueError("conflicting_reply_changes")
        return self


class ChoiceQuoteRequired(Gap):
    """The caller may validate the edit for a retry, never execute this candidate."""

    def __init__(self, candidate, proposal):
        super().__init__("choice_quote_required", "ambiguous")
        self.candidate = candidate
        self.proposal = proposal


def confirmed_cancel(task, proposal: ReplyProposal, *, rows=()) -> bool:
    """The caller checks ownership and publication before consuming the live pause."""
    opened = task.get("open")
    text = task["question"].strip()
    if (
        not opened
        or opened["id"] != proposal.prompt_id
        or not proposal.cancel
        or proposal.choice
        or proposal.cancel.strip() != text
        or not _CANCEL.fullmatch(norm(text))
    ):
        return False
    field = "sheet" if opened["slot"] == "sheet" else "label"
    command = norm(text).rstrip(" .!")
    return not any(norm(title).rstrip(" .!") == command for title in opened["options"]) and not any(
        norm(row.get(field)).rstrip(" .!") == command for row in rows
    )


def _span(text, quote):
    """An ambiguous occurrence cannot serve as the origin of a revision."""
    pattern = re.compile(rf"(?<!\w){re.escape(quote)}(?!\w)")
    hit = pattern.search(text)
    if (
        not quote.strip()
        or not hit
        or hit.start() != text.find(quote)
        or pattern.search(text, hit.end())
    ):
        raise Gap("unconfirmed_reply_fragment", "ambiguous")
    return hit.span()


def _check_extra(quote, *, replacing):
    """A second goal cannot contain a competing choice. Its subject is checked separately."""
    text = norm(quote)
    rest, years = re.subn(rf"\b{_YEAR_KEY.pattern}\b", " ", text)
    if (
        years > 1
        or re.search(r"\d", rest)
        or re.search(r"[.!?;]\s+\S", text)
        or re.search(r"\b(?:нет|или|либо|но|no|or|but)\b", text)
        or any(ordinal_number(word) for word in re.findall(r"\w+", text))
        or not replacing
        and (
            NEGATION.search(text)
            or re.search(r"\b(?:вместо|только|замени\w*|instead|only|replace)\b", text)
        )
    ):
        raise Gap("ambiguous_reply", "ambiguous")


def _frame(text):
    return norm(re.sub(r"[,.;!?]", " ", text))


def _check_spans(text, slot, proposal):
    """Only neutral framing may remain outside the two exact fragments."""
    start, end = _span(text, proposal.choice)
    quoted = start > 0 and re.fullmatch(_TITLE, text[start - 1 : end + 1])
    if quoted:
        start, end = start - 1, end + 1
    left, right = text[:start], text[end:]
    if extra := proposal.additional or proposal.replacement:
        _check_extra(extra.quote, replacing=bool(proposal.replacement))
        a, b = _span(text, extra.quote)
        if a >= end and not _frame(text[b:]):
            # A sheet or year attached to the new request cannot answer
            # the old one. Require a separate clause or an explicit addition.
            right = _frame(text[end:a])
            if proposal.additional:
                right, joined = re.subn(rf"\b{_JOIN}$", "", right)
                if not (
                    joined
                    or re.search(r"[.;!?]", text[end - 1 : a])
                    or re.match(rf"{_JOIN}\b", norm(extra.quote))
                ):
                    raise Gap("ambiguous_reply", "ambiguous")
            elif not re.search(r"[,.;!]", text[end - 1 : a]):
                raise Gap("ambiguous_reply", "ambiguous")
        elif b <= start and not _frame(text[:a]):
            left = text[b:start]
            if not re.search(r"[.;!?]", text[b - 1 : start]):
                raise Gap("ambiguous_reply", "ambiguous")
        else:
            raise Gap("unconfirmed_reply_fragment", "ambiguous")
    elif proposal.period is not None:
        a, _ = _span(text, proposal.period)
        # Bare digits after a title might be part of the title itself.
        if a < end or not re.fullmatch(
            r"(?:но |but )?(?:уже |now )?(?:за|в|на|for|on|"
            r"(?:(?:год|период) (?:замени|измени)|(?:замени|измени) (?:год|период)) на|"
            r"(?:change|replace) (?:the )?(?:year|period) (?:to|with)) "
            rf"{_YEAR_KEY.pattern}(?: году?)?"
            r"(?: пожалуйста| please)?",
            _frame(text[end:]),
        ):
            raise Gap("unconfirmed_period", "ambiguous")
        right = ""

    markers = {
        "sheet": ("(?:на )?листе?|(?:on )?(?:the )?sheet|the|по", "лист|листу|sheet"),
        "row": ("строку|(?:the )?row|the|по", "строку|строка|строке|row"),
        "period": ("за|в|на|for|on", "год|году|year"),
    }
    before, after = markers[slot]
    frame = norm(f"{_frame(left)} @ {_frame(right)}")
    if not re.fullmatch(
        r"(?:(?:пожалуйста|please) )?(?:(?:давай(?:те)?|выбираю|берем|возьми|use|choose) )?"
        rf"(?:(?:{before}) )?@(?: (?:{after}|вариант|option))?(?: (?:пожалуйста|please))?",
        frame,
    ):
        raise Gap("unconfirmed_reply_fragment", "ambiguous")
    return bool(quoted)


def _repair_candidate(task, proposal):
    """Test a copied menu name against one actual ordinal, solely to allow a repair."""
    question = task["question"]
    options = task["open"]["options"]
    if proposal.choice in question or proposal.choice not in options:
        return None
    ordinals = [word for word in re.findall(r"\w+", question) if ordinal_number(norm(word))]
    if len(ordinals) != 1:
        raise Gap("ambiguous_reply", "ambiguous")
    # Copying a previous subject is another quoting error only if the entire
    # current turn can independently be accounted for as a single choice.
    changes = {"choice": ordinals[0]}
    if proposal.additional and any(
        proposal.additional.quote == part["quote"] for part in task["parts"]
    ):
        changes["additional"] = None
    return proposal.model_copy(update=changes)


def confirm_reply(task, identity, rows, proposal: ReplyProposal) -> dict:
    """Return a candidate task. The caller must admit any additional goal before commit."""
    opened = task.get("open")
    if (
        not opened
        or proposal.prompt_id != opened.get("id")
        or len(identity) != 6
        or not all(identity[4:])
        or task["job"] != identity[3]
    ):
        raise Gap("stale_clarification", "unavailable")
    saved = check_prompt(task, identity[:4])
    if any(old and old != new for old, new in zip(saved, identity, strict=True)):
        raise Gap("stale_clarification", "unavailable")
    slot = opened["slot"]
    if slot not in {"sheet", "row", "period"} or NEGATION.search(norm(proposal.choice)):
        raise Gap("ambiguous_reply", "ambiguous")
    repair = _repair_candidate(task, proposal)
    requested = proposal.choice
    proposal = repair or proposal
    quoted = _check_spans(task["question"], slot, proposal)
    updated = apply_reply(task, identity, rows, quote=proposal.choice)
    if updated.get("open") or quoted and norm(updated["reply"]["value"]) != norm(proposal.choice):
        raise Gap("unconfirmed_choice", "ambiguous")
    index = proposal.option_index
    if index is not None and (
        index > len(opened["options"]) or opened["options"][index - 1] != updated["reply"]["value"]
    ):
        raise Gap("unconfirmed_choice", "ambiguous")
    if proposal.replacement and (slot != "sheet" or len(updated["changed"]) != 1):
        raise Gap("ambiguous_reply", "ambiguous")
    if proposal.period is not None:
        if slot == "period" or len(updated["changed"]) != 1:
            raise Gap("unconfirmed_period", "ambiguous")
        [number] = updated["changed"]
        updated = change_period(updated, number, proposal.period, task["turn"])
    if slot == "period" or proposal.period:
        for n in updated["changed"]:
            req = task["requirements"][n - 1]
            if proposal.period and (
                len(req["conditions"]) != 1
                or not _YEAR_KEY.fullmatch(req["conditions"][0]["value"][0])
            ):
                raise Gap("unconfirmed_period", "ambiguous")
            point = updated["parts"][n - 1]["periods"][0]
            if point in req["forbidden_inputs"] + req["excluded_outputs"]:
                raise Gap("unconfirmed_period", "ambiguous")
    if repair:
        if updated["reply"]["value"] != requested:
            raise Gap("unconfirmed_choice", "ambiguous")
        raise ChoiceQuoteRequired(updated, repair)
    return updated
