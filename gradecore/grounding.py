"""Grounding: lexical support of an answer by its retrieved contexts, plus cheap
deterministic contradiction checks. The retrieval/RAG lens of gradecore.

READ THIS BEFORE TRUSTING A PASS. `grounding_score` (also exported as
`lexical_support_score`) is word overlap: the fraction of the answer's content
tokens that also appear somewhere in the contexts. It is NOT a faithfulness or
entailment measure. "Mars is the hottest planet" has every one of its words in
"Venus is the hottest planet. Mars is cold." and scores 1.0.

The `grounding` grader therefore adds `contradiction_flags`, four cheap checks run
per answer sentence, and FAILS when any fires:

1. unsupported sentence: a sentence whose own lexical support is below the
   threshold (stops a fabricated sentence riding on a well-supported one).
2. negation mismatch: every context sentence that shares at least half of the
   claim's content words has the opposite polarity (one says not/no/never/n't and
   the other does not).
3. numbers and units: a number in the claim that appears nowhere in the
   contexts, or appears only with a different known unit (460 kelvin vs 460
   degrees).
4. entity not with its predicate: no single context sentence contains the
   claim's distinctive entities (capitalised words) together with at least half
   of the rest of its content words.

These are lexical heuristics. They catch the obvious cases tabulated in README.md
(and pinned by tests/test_grounding_contradictions.py) and miss anything that
needs real reading: role swaps inside one sentence, antonyms ("cold" for "hot"),
comparatives, numbers written as words, paraphrased negation ("failed to"), and
claims spread across sentences. They also over-flag (a true negated claim the
context never states, a capitalised discourse word absent from the context), which
is the safe direction for a gate. For anything consequential, pair them with a
real entailment check.

The tokenizer is Unicode-aware: NFKC, casefold, then runs of letters and digits
(`[^\\W_]+`); Han, Hiragana and Katakana characters are one token each, because
those scripts do not separate words with spaces. On pure ASCII text this produces
exactly the tokens of the original rag-eval-lab tokenizer (lowercase
`[a-z0-9]+`), so ASCII scores are unchanged; non-ASCII text now scores on its own
words instead of being dropped. Pure and deterministic, no LLM-as-judge.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import List, Sequence

from ._text import as_text
from .graders import _MINUS, _NUM_RE, _coerce
from .verdict import GradeInput, Grader, Verdict, check_severity

_TOKEN_RE = re.compile(r"[^\W_]+")

# Scripts written without spaces between words: one token per character.
_PER_CHAR_RANGES = (
    (0x3040, 0x309F),   # Hiragana
    (0x30A0, 0x30FF),   # Katakana
    (0x31F0, 0x31FF),   # Katakana phonetic extensions
    (0x3400, 0x4DBF),   # CJK Extension A
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
    (0x20000, 0x3134F), # CJK Extensions B to G
)


def _per_char(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _PER_CHAR_RANGES)


def _split_word(w: str) -> List[str]:
    if w.isascii():
        return [w]
    out: List[str] = []
    buf = ""
    for ch in w:
        if _per_char(ch):
            if buf:
                out.append(buf)
                buf = ""
            out.append(ch)
        else:
            buf += ch
    if buf:
        out.append(buf)
    return out


def tokenize(text: str | None) -> List[str]:
    """NFKC, casefold, runs of letters and digits; Han and kana one per character.

    On ASCII input this equals the original ``[a-z0-9]+`` over ``text.lower()``.
    None reads as ''."""
    t = unicodedata.normalize("NFKC", as_text(text)).casefold()
    out: List[str] = []
    for w in _TOKEN_RE.findall(t):
        out.extend(_split_word(w))
    return out


# Common function words, so grounding measures *content* overlap rather than
# stopword coincidence. Identical to rag-eval-lab's ``_STOP``.
STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "to", "of", "in", "on", "for", "with", "as", "by", "at", "it", "its",
    "this", "that", "these", "those", "from", "into", "than", "then", "so",
    "you", "your", "i", "we", "they", "he", "she", "them", "can", "will",
})

FAITHFULNESS_THRESHOLD = 0.6


def content_tokens(text: str | None) -> List[str]:
    """Tokens that carry meaning: everything but the stopwords."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def _contexts(contexts) -> List[str]:
    if contexts is None:
        return []
    if isinstance(contexts, str):
        return [contexts]
    return [as_text(c) for c in contexts]


def grounding_score(answer: str | None, contexts: Sequence[str]) -> float:
    """LEXICAL SUPPORT: the fraction of the answer's content tokens that appear in
    any of ``contexts``. Word overlap only; see the module docstring for what that
    cannot see (negation, swapped entities, wrong numbers).

    ``1.0`` = every content word appears in a retrieved chunk. An empty answer
    scores ``0.0`` (there is no content to ground). That ``0.0`` is a floor, not a
    claim that an honest "I don't know" is a hallucination; that is the job of
    ``must_abstain``. A bare string passed as ``contexts`` is one context, not a
    list of characters."""
    ans = content_tokens(answer)
    if not ans:
        return 0.0
    supported: set = set()
    for c in _contexts(contexts):
        supported |= set(content_tokens(c))
    grounded = sum(1 for t in ans if t in supported)
    return grounded / len(ans)


lexical_support_score = grounding_score


# --------------------------------------------------------------------------- checks

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|(?<=[\u3002\uff01\uff1f\uff1b])|\n+")

NEGATION_CUES = frozenset({
    "not", "no", "never", "none", "nor", "neither", "without", "cannot", "nobody",
    "nothing", "nowhere", "non",
})
_NT_RE = re.compile(r"n['\u2019]t\b")

# A small closed vocabulary, so "300 patients" vs "300 participants" is not a unit
# conflict. Values are the canonical unit.
_UNITS = {
    "percent": "percent", "%": "percent", "pct": "percent",
    "celsius": "celsius", "fahrenheit": "fahrenheit", "kelvin": "kelvin",
    "degree": "degrees", "degrees": "degrees", "deg": "degrees",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "cm": "cm", "mm": "mm", "mile": "mile", "miles": "mile", "ft": "ft", "feet": "ft",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg", "g": "g", "gram": "g", "grams": "g",
    "mg": "mg", "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l", "ml": "ml",
    "s": "s", "sec": "s", "second": "s", "seconds": "s", "min": "min", "minute": "min",
    "minutes": "min", "h": "h", "hr": "h", "hour": "h", "hours": "h", "day": "day",
    "days": "day", "week": "week", "weeks": "week", "month": "month", "months": "month",
    "year": "year", "years": "year", "mph": "mph", "kph": "kph",
    "dollar": "usd", "dollars": "usd", "usd": "usd", "euro": "eur", "euros": "eur",
    "eur": "eur",
}
_SCALES = {"c": "celsius", "f": "fahrenheit", "k": "kelvin",
           "celsius": "celsius", "fahrenheit": "fahrenheit", "kelvin": "kelvin"}
_UNIT_AFTER = re.compile(r"\s*(%|\u00b0\s*[^\W\d_]*|[^\W\d_]+)(?:\s+([^\W\d_]+))?")


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def _negated(text: str) -> bool:
    t = unicodedata.normalize("NFKC", text).casefold()
    return bool(NEGATION_CUES.intersection(tokenize(t))) or bool(_NT_RE.search(t))


def _numbers_with_units(text: str):
    """(value, canonical unit or None) for each number, read like `number` does."""
    src = unicodedata.normalize("NFKC", text).translate(_MINUS)
    out = []
    for m in _NUM_RE.finditer(src):
        sign = m.group("sign")
        if sign and m.start() > 0 and src[m.start() - 1].isalnum():
            sign = None
        if m.start("num") > 0 and src[m.start("num") - 1].isalpha():
            continue    # "COVID19", "B12": part of a name, not a quantity
        try:
            v = float(m.group("num").replace(",", "") + (m.group("exp") or ""))
        except ValueError:  # pragma: no cover
            continue
        if sign:
            v = -v
        unit = None
        u = _UNIT_AFTER.match(src, m.end())
        if u:
            first = u.group(1).casefold().replace(" ", "")
            second = (u.group(2) or "").casefold()
            if first.startswith("\u00b0"):
                unit = _SCALES.get(first[1:] or second, "degrees")
            elif first in ("degree", "degrees", "deg") and second in _SCALES:
                unit = _SCALES[second]
            else:
                unit = _UNITS.get(first)
        out.append((v, unit))
    return out


def _cap_tokens(text: str):
    """[(token, capitalised, position)] over the NFKC text, case kept for the test."""
    t = unicodedata.normalize("NFKC", text)
    out = []
    for i, w in enumerate(_TOKEN_RE.findall(t)):
        for tok in _split_word(w.casefold()):
            out.append((tok, w[:1].isupper(), i))
    return out


# Sentence openers that are not entities even when capitalised and absent from the
# contexts ("According to the passage, ...").
_DISCOURSE = frozenset({
    "according", "however", "therefore", "thus", "overall", "also", "yes", "no",
    "based", "additionally", "finally", "first", "second", "third", "answer",
    "in", "on", "so", "here", "there", "both", "while", "although", "because",
    "since", "if", "when", "today", "currently", "generally", "specifically",
    "note", "notably", "unfortunately", "sure", "certainly", "indeed", "not",
})


# Upper bound on context-sentence comparisons per answer. Beyond it the answer is
# FAILED with an "incomplete" flag rather than cleared unchecked.
MAX_CHECK_WORK = 2_000_000


def _half(n: int) -> int:
    return max(1, math.ceil(n / 2))


def contradiction_flags(answer: str | None, contexts: Sequence[str], *,
                        threshold: float = FAITHFULNESS_THRESHOLD) -> List[str]:
    """Every contradiction heuristic that fires, as human-readable strings; [] when
    none does. See the module docstring for the four checks and their limits."""
    ctx_texts = _contexts(contexts)
    ctx_sents = [s for c in ctx_texts for s in _sentences(c)]
    sent_tokens = [set(content_tokens(s)) for s in ctx_sents]
    ctx_neg = [_negated(s) for s in ctx_sents]
    all_tokens = set().union(*sent_tokens) if sent_tokens else set()
    postings: dict = {}
    for i, st in enumerate(sent_tokens):
        for t in st:
            postings.setdefault(t, []).append(i)
    ctx_caps = {tok for c in ctx_texts for tok, cap, _ in _cap_tokens(c) if cap}
    ctx_units: dict = {}
    for c in ctx_texts:
        for v, u in _numbers_with_units(c):
            ctx_units.setdefault(v, []).append(u)
    flags: List[str] = []
    work = 0

    def candidates(tokens, h):
        """Context sentences sharing at least h of `tokens`. By pigeonhole such a
        sentence holds one of the len(tokens) - h + 1 rarest tokens, so only their
        posting lists are scanned."""
        nonlocal work
        if h <= 0:
            return list(range(len(sent_tokens)))
        ranked = sorted(tokens, key=lambda t: len(postings.get(t, ())))
        ids = set()
        for t in ranked[: len(ranked) - h + 1]:
            ids.update(postings.get(t, ()))
        work += len(ids)
        return [i for i in ids if sum(1 for t in tokens if t in sent_tokens[i]) >= h]

    for claim in _sentences(as_text(answer)):
        if work > MAX_CHECK_WORK:
            flags.append(f"contradiction checks incomplete: input too large (more than "
                         f"{MAX_CHECK_WORK} sentence comparisons), so this answer is not cleared")
            break
        ct = content_tokens(claim)
        if not ct:
            continue
        short = claim if len(claim) <= 60 else claim[:59] + "\u2026"

        # 1. per-sentence lexical support
        frac = sum(1 for t in ct if t in all_tokens) / len(ct)
        if frac < threshold:
            flags.append(f"unsupported sentence ({frac:.2f} < {threshold:.2f}): {short!r}")
            continue

        # 2. negation polarity against the context sentences that discuss the claim
        q = [t for t in dict.fromkeys(ct) if t not in NEGATION_CUES]
        if q:
            cand = candidates(q, _half(len(q)))
            neg = _negated(claim)
            if cand and all(ctx_neg[i] != neg for i in cand):
                flags.append("negation mismatch ("
                             + ("claim negated, context not" if neg
                                else "context negated, claim not") + f"): {short!r}")

        # 3. numbers and units
        for v, unit in _numbers_with_units(claim):
            same = ctx_units.get(v, [])
            if not same:
                flags.append(f"number {v:g} is not in the context: {short!r}")
            elif unit and all(cu and cu != unit for cu in same):
                flags.append(f"unit conflict for {v:g}: claim says {unit}, context says "
                             f"{sorted({cu for cu in same if cu})}: {short!r}")

        # 4. distinctive entities must share a context sentence with the predicate
        ents = []
        for tok, cap, pos in _cap_tokens(claim):
            if (not cap or tok in STOPWORDS or tok in NEGATION_CUES or tok.isdigit()
                    or (len(tok) == 1 and tok.isascii())):   # "°C", "Type A": not entities
                continue
            if pos > 0 or tok in ctx_caps or (tok not in all_tokens and tok not in _DISCOURSE):
                ents.append(tok)
        ents = list(dict.fromkeys(ents))
        if ents:
            pred = [t for t in q if t not in ents]
            need = _half(len(pred)) if pred else 0
            ids = None
            for e in sorted(ents, key=lambda t: len(postings.get(t, ()))):
                post = set(postings.get(e, ()))
                ids = post if ids is None else ids & post
                if not ids:
                    break
            work += len(ids or ())
            ok = any(sum(1 for t in pred if t in sent_tokens[i]) >= need for i in (ids or ()))
            if not ok:
                flags.append(f"entity {', '.join(ents)} not supported in the same sentence as "
                             f"{' '.join(pred) or 'the claim'}: {short!r}")
    return flags


def _fmt_pair(frac: float, threshold: float) -> str:
    a, b = f"{frac:.2f}", f"{threshold:.2f}"
    if a == b and frac != threshold:
        a, b = f"{frac:.6f}", f"{threshold:.6f}"
    return a, b


def _shown_score(frac: float, ok: bool, threshold: float) -> float:
    """round(frac, 4), except a FAIL never displays a score at or above its threshold."""
    s = round(frac, 4)
    if not ok and s >= threshold:
        s = math.floor(frac * 10_000) / 10_000
        if s >= threshold:      # pragma: no cover - threshold not a multiple of 1e-4
            s = math.nextafter(threshold, 0.0)
    return s


def _check_threshold(name: str, threshold) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) \
            or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError(f"{name}(): threshold must be a number in (0, 1], got {threshold!r}; "
                         f"at 0 or below an empty answer passes")
    return float(threshold)


def grounding(threshold: float = FAITHFULNESS_THRESHOLD, *, severity: str = "med",
              contradictions: bool = True) -> Grader:
    """A grader: is the answer (``text``) lexically supported by its ``contexts``,
    with no obvious contradiction?

    PASSES when ``grounding_score >= threshold`` AND (with ``contradictions=True``,
    the default) ``contradiction_flags`` is empty. The score is the lexical support
    fraction; when a contradiction fires the verdict fails with score 0.0 and the
    flags in ``detail``. ``contradictions=False`` gives the 0.10.x word-overlap-only
    grader. ``threshold`` must be in (0, 1]. Read the module docstring for what
    these checks catch and miss: a pass means "no lexical red flag", not "true".
    """
    check_severity(severity)
    threshold = _check_threshold("grounding", threshold)

    def _grounding(gi: GradeInput) -> Verdict:
        gi, _bad = _coerce(gi, "grounding", severity)
        if _bad:
            return _bad
        frac = grounding_score(gi.text, gi.contexts)
        ok = frac >= threshold
        flags = contradiction_flags(gi.text, gi.contexts, threshold=threshold) \
            if (ok and contradictions) else []
        a, b = _fmt_pair(frac, threshold)
        if flags:
            return Verdict(passed=False, score=0.0, severity=severity,
                           detail=f"lexical support {a} >= {b}, but contradicted: "
                                  + "; ".join(flags),
                           grader_id="grounding")
        return Verdict(
            passed=ok,
            score=_shown_score(frac, ok, threshold),
            severity="none" if ok else severity,
            detail=(f"grounded {a} >= {b}" if ok
                    else f"grounded {a} < {b} threshold: unsupported content"),
            grader_id="grounding",
        )

    return _grounding
