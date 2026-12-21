# Offline scoring for annual v2 dialogues

Run from the FCA checkout with Python 3.12 or later. Only the standard library is used.

```sh
uv run --no-sync python scripts/score_dialogues.py path/to/run path/to/new-scores.json
uv run --no-sync pytest tests/test_score_dialogues.py
```

The output must be a new file. The tool reads four UTF-8 files in the run directory.
Freeze the questions, goals and source independently of the agent before collecting replies.

* `cases.json` is a list of objects with unique `id`, `book` and ordered `turns`.
  Each turn has `q` and a list of `expected` goals. Include every requested part.
  Annual goals have `kind` (read, min, max, sub or pct_change), `sheet`, `label`, `unit`,
  parallel arrays `periods` (integer years), `cells` and `values` (unscaled), plus
  `result` for calculations. Supply all periods for an extremum, including ties.
  Optional `hits` lists the winning years. Supply `excluded` for explicitly removed years.
  Keep them in the frozen source calendar and out of `periods`. For calculations the
  scorer compares the displayed exclusions to this list. For reads, showing an
  excluded year is wrong unless another read goal requests it. An extra year from
  the requested series without a clear rule requires review. Overlapping goals
  need distinct lines, matched independently of the order of goals and answers.
  Binary inputs are minuend then subtrahend, or current then base. Give just these two.
  Use `{"kind":"ask","topic":"лист"}` for clarification. Include the human reply as
  the next turn with its own numeric goals. The scorer recognizes direct questions
  like “Which sheet?” or “На каком листе?”. An unrelated question, an unparsed
  monetary assertion or unclear wording requires manual review. For legacy ask
  records without a topic the scorer checks explicit requests about sheet, year or row.
* `books.json` maps each book key to an object with `job`.
* `sources.json` maps each book key to an object with `snapshot` and `checks`.
  Each source point needs `sheet`, `cell`, `year`, `label`, `value`, `ok` and preferably
  `unit`. Add `phase` and `scenario` to check those fields. Legacy sources omit units,
  so the evaluator uses the frozen goals for the same book, sheet and label.
* Each line of `results.jsonl` contains one turn with `id`, `turn` (one-based),
  `book`, `q`, `http`, `answer`, `cit`, `ask`, `gaps` and optionally `ok` for comparison.
  Keep the order and multiplicity of public citations as emitted by v2
  `finish_output`. A read consumes one citation. A calculation consumes one per
  displayed checked year in order. Extra readings are checked separately. Unknown
  lines with ambiguous citation counts require manual review. The scorer checks
  the full source label, including any slashes, with or without a path prefix.
  Legacy sources do not provide evidence for the prefix itself.
  See [synthetic examples](../tests/test_score_dialogues.py).

The report gives case and turn counts and per-line checks. IDs only join records.
A case passes (`correct`) when every goal is met and every needed question is followed
by a successful continuation. A final needed question leaves it `pending`.
Check `wrong` even on partial replies. A wrong calculation takes priority over a stop.
`incomplete` includes unconfirmed goals and explicitly restricted partial extrema.
A verified endpoint calculation can pass despite gaps outside the requested periods.
`unnecessary`, `stop`, `missing` and `manual` distinguish extra questions, technical
stops, absent turns and cases needing review. Duplicate records and inconsistent
inputs raise errors.

The parser targets v2 scope's Russian output for annual monetary facts in
`тыс. руб.` and `млн руб.`, including a direct read requested «в рублях».
It accepts absolute error up to 1e-8 for displayed approximations marked ≈.
Qualitative tasks, alternative answers, other layouts and unfamiliar prose
need human review. A generic refusal alone never completes a task. The scorer
does not infer hidden actions, judge free-form reasoning or fill missing goals
in old manifests. Review the frozen expectations before comparing runs.
