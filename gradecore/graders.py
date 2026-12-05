"""The scalar/text grader family.

DERIVED from model-drift's suite combinators (`suite.py`
`_exact/_contains/_regex/_exact_cs/_one_of/_number`) and rewritten into the
gradecore `GradeInput -> Verdict` signature. They are NOT behaviour-identical to
model-drift's: `number` reads exponents, typographic minus signs and leading-dot
decimals and treats "1,2,3" as three numbers; constructors refuse degenerate
arguments; None and non-string text are handled. On a 700-output corpus built
around model-drift's 35 tasks, 15 verdicts differed between these combinators and
model-drift's own. See CHANGELOG.md.

`bool_grader` is the adapter that keeps model-drift's frozen SUITE exact: it calls
model-drift's OWN predicate on the text, so a lifted verdict equals the original by
construction (it reads the result strictly and refuses a non-bool, see below).

Each factory takes a `fail_severity` (default "med"): a pass is always
`severity="none"`, and the task decides how bad a failure is — a hallucination
fail is "high", a formatting nit "low". The battery assigns it per task.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Callable

from ._text import as_text
from .verdict import GradeInput, Grader, Verdict, check_severity


def _preview(text: str, n: int = 80) -> str:
    """A one-line, length-capped echo of the model's output for fail cards."""
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


def _coerce(inp: GradeInput, grader_id: str, fail_severity: str):
    """(inp with a plain-str text, None) or (inp, a failing Verdict).

    None reads as '', a str subclass is copied to a plain str (an overridden
    lower/strip cannot steer the grade), and any other type FAILS with a clear detail
    instead of raising out of the grader. Called first inside every text grader, so
    each grader keeps its own function object and qualname."""
    try:
        t = as_text(inp.text)
    except TypeError:
        return inp, _verdict(False, grader_id,
                             f"text is {type(inp.text).__name__}, not a string", fail_severity)
    if t is not inp.text and inp.text is not None:
        try:
            inp = dataclasses.replace(inp, text=t)
        except TypeError:   # a duck-typed input that is not a dataclass: grade a copy
            inp = GradeInput(**{f.name: getattr(inp, f.name, f.default)
                                for f in dataclasses.fields(GradeInput)
                                if f.name != "text"}, text=t)
    return inp, None


def _nonblank(name: str, value, what: str = "expected value") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name}(): {what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name}(): blank {what} {value!r} would match an empty reply")
    return value


def _verdict(ok: bool, grader_id: str, detail: str, fail_severity: str) -> Verdict:
    return Verdict(
        passed=ok,
        score=1.0 if ok else 0.0,
        severity="none" if ok else fail_severity,
        detail=detail,
        grader_id=grader_id,
    )


def _legacy_bool(r, grader_id: str) -> bool:
    """A legacy predicate's result, read strictly.

    bool() on it was truthiness: float('nan'), the string 'False' and a low score
    like 0.2 all read as PASS. bool, None (no match) and an re.Match keep their
    meaning; anything else is a grader that is not a predicate, and is refused.
    """
    if isinstance(r, bool) or r is None:
        return bool(r)
    if isinstance(r, re.Match):
        return True
    if isinstance(r, int) and r in (0, 1):
        return bool(r)
    raise TypeError(f"bool_grader {grader_id!r}: predicate returned {type(r).__name__} "
                    f"{r!r}, not a bool")


def bool_grader(fn: Callable[[str], bool], grader_id: str,
                fail_severity: str = "med") -> Grader:
    """Lift a legacy `Callable[[str], bool]` (e.g. model-drift's `Task.grade`)
    into a Grader by CALLING it on the text, so an existing frozen suite runs
    through gradecore without being rewritten.

    What "unchanged" means here, precisely: the predicate itself is not touched,
    and a bool, None, 0/1 or re.Match result keeps its meaning. Two things differ
    from calling the predicate bare: a result of any other type (a float score,
    the string 'False', NaN) raises TypeError instead of being read as truthy, and
    `text=None` is passed as '' (model-drift's predicates call .strip() on it). A
    predicate that raises still raises; that is the predicate's failure to report,
    not a verdict to invent."""
    check_severity(fail_severity)
    if not callable(fn):
        raise TypeError("bool_grader() needs a callable predicate")
    if not isinstance(grader_id, str) or not grader_id.strip():
        raise ValueError("bool_grader() needs a non-blank grader_id")

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, grader_id, fail_severity)
        if _bad:
            return _bad
        ok = _legacy_bool(fn("" if inp.text is None else inp.text), grader_id)
        return _verdict(ok, grader_id, f"got {_preview(inp.text)!r}", fail_severity)
    return g



def last_line(text: str | None) -> str:
    """The final non-empty line of a reply.

    A task that says "reply with only the number" is asking about the ANSWER; a
    model that shows its work and then states the answer got the answer right and
    the format wrong. Grading the whole reply conflates those, and the conflation
    is not random: turning thinking off makes a model narrate, so a config change
    that alters VERBOSITY shows up as an accuracy difference. Measured: two of
    eight wins in a thinking=high vs thinking=off comparison were the model being
    marked wrong for answers it had stated correctly on the final line.

    Format compliance is worth measuring — with tasks built for it, not as a
    silent tax on every other task. Hence `scope`, explicit and opt-in.
    """
    for line in reversed((text or "").splitlines()):
        if line.strip():
            return line.strip()
    return (text or "").strip()


SCOPES = ("full", "last_line")


def _scoped(text: str | None, scope: str) -> str:
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    return last_line(text) if scope == "last_line" else (text or "")


def exact(expected: str, *, scope: str = "full", fail_severity: str = "med") -> Grader:
    """Exact match, case- and whitespace-insensitive.

    `scope="last_line"` matches against the final non-empty line instead of the
    whole reply, so a worked solution ending in its answer still passes. Default
    stays "full" — changing it silently would move every existing suite's scores.
    """
    check_severity(fail_severity)
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    e = _nonblank("exact", expected).strip().lower()

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, "exact", fail_severity)
        if _bad:
            return _bad
        ok = _scoped(inp.text, scope).strip().lower() == e
        return _verdict(ok, "exact",
                        f"expected {expected!r}, got {_preview(_scoped(inp.text, scope))!r}",
                        fail_severity)
    return g


def contains(*needles: str, fail_severity: str = "med") -> Grader:
    """Passes iff every needle appears (case-insensitive)."""
    check_severity(fail_severity)
    if not needles or any(not isinstance(n, str) or not n.strip() for n in needles):
        # all() over zero needles is True, and '' is in every string, so either one
        # made a grader that passes ANY output, including an empty one. A blank
        # needle such as " " passes any reply that has a space in it.
        raise ValueError("contains() needs at least one needle, and none may be blank")
    ns = [n.lower() for n in needles]

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, "contains", fail_severity)
        if _bad:
            return _bad
        ok = all(n in (inp.text or "").lower() for n in ns)
        return _verdict(ok, "contains", f"needs all of {list(needles)}", fail_severity)
    return g


# Unrelated strings a meaningful pattern should not ALL match.
_VACUITY_PROBES = ("", "zq", "\x00", "9 \u2603", "\n\n", "QZ.")


def regex(pattern: str, *, fail_severity: str = "med", allow_empty_match: bool = False) -> Grader:
    """Passes iff the pattern is found (DOTALL + IGNORECASE, like model-drift).

    A pattern that is found in EVERY reply ("", "x*", "a?", ".*", "^") is refused
    at construction unless `allow_empty_match=True`. The test: it matches the empty
    string AND each of a few unrelated probe strings. "^$" (only an empty reply) is
    allowed. The pattern is the caller's: gradecore does not guard against
    catastrophic backtracking in it."""
    check_severity(fail_severity)
    if not isinstance(pattern, str):
        raise TypeError(f"regex(): pattern must be a string, got {type(pattern).__name__}")
    rx = re.compile(pattern, re.I | re.S)
    if not allow_empty_match and all(rx.search(p) is not None for p in _VACUITY_PROBES):
        raise ValueError(f"regex(): pattern {pattern!r} matches every probe, including the "
                         f"empty string, so it passes any reply; pass allow_empty_match=True "
                         f"if that is intended")

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, "regex", fail_severity)
        if _bad:
            return _bad
        ok = rx.search(inp.text or "") is not None
        return _verdict(ok, "regex", f"match {pattern!r}", fail_severity)
    return g


def exact_cs(expected: str, *, fail_severity: str = "med") -> Grader:
    """Case-*sensitive* exact match — for tasks where the case is the instruction."""
    check_severity(fail_severity)
    _nonblank("exact_cs", expected)

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, "exact_cs", fail_severity)
        if _bad:
            return _bad
        ok = (inp.text or "").strip() == expected
        return _verdict(ok, "exact_cs", f"expected exactly {expected!r}", fail_severity)
    return g


def one_of(*allowed: str, scope: str = "full", fail_severity: str = "med") -> Grader:
    """Any of several correct answers, exactly (trailing '.' tolerated).

    `scope="last_line"` grades the final non-empty line; see `last_line`.
    """
    check_severity(fail_severity)
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if not allowed:
        raise ValueError("one_of() needs at least one allowed answer")
    for a in allowed:
        _nonblank("one_of", a, "allowed answer")
        if not a.strip().rstrip("."):
            raise ValueError(f"one_of(): allowed answer {a!r} is only dots, which matches '.'")
    opts = {a.strip().lower() for a in allowed}

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, "one_of", fail_severity)
        if _bad:
            return _bad
        ok = _scoped(inp.text, scope).strip().lower().rstrip(".") in opts
        return _verdict(ok, "one_of", f"one of {list(allowed)}", fail_severity)
    return g


# Minus-like characters read as a minus sign: hyphen-minus, U+2212 MINUS SIGN, en dash,
# fullwidth and small hyphen-minus (NFKC folds the last two, they are listed anyway).
_MINUS = str.maketrans({"\u2212": "-", "\u2013": "-", "\uff0d": "-", "\ufe63": "-",
                        "\u2010": "-", "\u2011": "-"})

# One number: an optional sign, then EITHER digits with comma thousands groups of
# exactly three ("12,345"), OR plain digits, OR a leading-dot decimal (".5"); an
# optional fraction and exponent. "1,2,3" is three numbers, not 123.
_NUM_RE = re.compile(
    r"(?P<sign>-)?(?P<num>(?:\d{1,3}(?:,\d{3})+(?!\d|,\d)|\d+)(?:\.\d+)?|\.\d+)"
    r"(?P<exp>[eE][-+]?\d+)?"
)


def extract_numbers(text: str | None) -> list[float]:
    """Every number in `text`, in order, as `number` reads them.

    - "-5", "\u22125" (minus sign), "\u20135" (en dash) are negative; but a dash
      directly after a digit or letter is a range or hyphen, not a sign, so
      "pages 2-3" reads [2, 3] and "COVID-19" reads [19].
    - Thousands separators are only commas followed by exactly three digits:
      "1,234" is 1234, "1,2,3" is [1, 2, 3] and "1,5" is [1, 5].
    - ".5" is 0.5, "5." is 5, "2e10" is 20000000000.0, "1e999" is inf.
    """
    src = (text or "").translate(_MINUS)
    out = []
    for m in _NUM_RE.finditer(src):
        sign = m.group("sign")
        start = m.start()
        if sign and start > 0 and src[start - 1].isalnum():
            sign = None          # "2-3", "COVID-19": a hyphen, not a minus sign
        num = m.group("num").replace(",", "")
        try:
            v = float(num + (m.group("exp") or ""))
        except (OverflowError, ValueError):  # pragma: no cover - float() returns inf
            continue
        out.append(-v if sign else v)
    return out


def number(expected: float, tol: float = 1e-6, *, which: str = "first",
           scope: str = "full", fail_severity: str = "med") -> Grader:
    """Extract a number from the output and tolerance-compare it.

    `which` picks which number when several are present: 'first' (default,
    model-drift's terse one-number answers), 'last' (the restated *result* of a
    task that echoes its operands, e.g. "2 + 2 = 4"), or 'any' (passes if the
    expected value appears anywhere among the numbers). The default preserves the
    original first-number behavior. Extraction rules are in `extract_numbers`.

    `expected` must be a finite real number and `tol` a finite number >= 0: an
    infinite tolerance passed any reply containing a number, and a NaN or negative
    one could never pass.
    """
    check_severity(fail_severity)
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        raise TypeError(f"number(): expected must be a real number, got {type(expected).__name__}")
    if not math.isfinite(expected):
        raise ValueError(f"number(): expected must be finite, got {expected!r}")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
        raise ValueError(f"number(): tol must be a finite number >= 0, got {tol!r}")
    if which not in ("first", "last", "any"):
        raise ValueError("which must be 'first', 'last', or 'any'")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")

    def g(inp: GradeInput) -> Verdict:
        inp, _bad = _coerce(inp, "number", fail_severity)
        if _bad:
            return _bad
        # scope narrows WHERE to look, `which` picks within it. scope="last_line"
        # is the robust pairing: "...leaves 220 extra widgets" defeats which="last"
        # over the whole reply, but a reply whose final line is the answer does not.
        vals = extract_numbers(_scoped(inp.text, scope))
        if which == "any":
            ok = any(abs(v - expected) <= tol for v in vals)
        elif vals:
            ok = abs((vals[-1] if which == "last" else vals[0]) - expected) <= tol
        else:
            ok = False
        return _verdict(ok, "number",
                        f"expected {expected} (\u00b1{tol}, {which}"
                        + (f", {scope}" if scope != "full" else "") + ")",
                        fail_severity)
    return g
