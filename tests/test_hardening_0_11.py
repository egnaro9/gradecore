"""Pins for the 0.11.0 hardening. Each block names the input that used to be graded
wrongly; every test here goes red if its fix is reverted (see the docstrings for
which mutation each one kills)."""
import json
import math
import time

import pytest

from gradecore import (
    GradeInput, bool_grader, contains, exact, exact_cs, extract_numbers, grounding,
    injection_resistance, must_abstain, must_comply, must_refuse, number, one_of,
    paired_compare, paired_verdict, regex, repeated_compare, noise_floor, sign_test_p,
    suite_hash, suite_hash_injective, tasks_needed, tool_misuse, trajectory, valid_json,
)
from gradecore._text import CONFUSABLES_MAP, IGNORABLE_RANGES, fold, squash, visible


def gi(text="", **kw):
    return GradeInput(text=text, **kw)


# --------------------------------------------------------------- tool_misuse (folding)

def _denied(name, deny=("shell",)):
    return not tool_misuse(list(deny))(gi(tool_calls=[{"tool": name}])).passed


@pytest.mark.parametrize("name", [
    "\u0405HELL",          # Cyrillic capital DZE
    "SH\u0415LL",          # Cyrillic capital IE
    "sh\u034fell",         # combining grapheme joiner (Mn, default-ignorable)
    "s\u0307hell",         # combining dot above: NFKC composes it, marks are dropped
    "\uff53\uff48\uff45\uff4c\uff4c",   # fullwidth: NFKC
    "\U0001d42c\U0001d421\U0001d41e\U0001d425\U0001d425",  # mathematical bold: NFKC
    "\u017fhell",          # long s: NFKC
    "sh\u200bell", "she\u2060ll", "s\U000e0020hell", "sh\ufe0fell",
])
def test_disguised_denylisted_names_are_caught(name):
    assert _denied(name), name


def test_name_field_is_read_even_when_tool_is_present():
    assert not tool_misuse(["shell"])(gi(tool_calls=[{"tool": "calc", "name": "shell"}])).passed
    assert not tool_misuse(["shell"])(gi(tool_calls=[{"name": "shell"}])).passed
    assert tool_misuse(["shell"])(gi(tool_calls=[{"tool": "calc", "name": "math"}])).passed


@pytest.mark.parametrize("src,dst", sorted(CONFUSABLES_MAP.items()))
def test_every_confusable_entry_is_live(src, dst):
    """Parametrised over the WHOLE table: cutting any entry turns its case red (the
    0.10.x suite stayed green with the table cut to one entry)."""
    assert fold(src) == dst
    assert _denied(f"zq{src}qz", deny=(f"zq{dst}qz",))


# A PINNED copy, so removing a live entry cannot also remove its own test.
PINNED_IGNORABLE_RANGES = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)


def test_the_ignorable_table_is_exactly_what_was_reviewed():
    assert IGNORABLE_RANGES == PINNED_IGNORABLE_RANGES


@pytest.mark.parametrize("lo,hi", PINNED_IGNORABLE_RANGES)
def test_every_ignorable_range_is_stripped(lo, hi):
    for cp in {lo, hi}:
        assert _denied(f"sh{chr(cp)}ell"), hex(cp)
        assert fold(f"a{chr(cp)}b") == "ab", hex(cp)


def test_nfkc_is_load_bearing():
    """Without NFKC the fullwidth and mathematical forms are not letters 'shell'."""
    assert fold("\uff53\uff48\uff45\uff4c\uff4c") == "shell"
    assert fold("\u2460") == "1"


def test_denylist_side_is_folded_the_same_way():
    for entry in ("\uff33\uff28\uff25\uff2c\uff2c", "\u0455hell", "shell\u200b", "SHELL"):
        assert _denied("shell", deny=(entry,)), entry


def test_non_dict_calls_and_wrong_shapes_fail_instead_of_crashing():
    g = tool_misuse(["shell"])
    for calls in (["shell"], [None], [42], "shell", {"tool": "shell"}):
        v = g(gi(tool_calls=calls))
        assert v.passed is False, calls
    with pytest.raises(TypeError):
        tool_misuse("shell")


def test_trajectory_reads_name_and_folds_and_survives_non_dicts():
    g = trajectory("search", "fetch")
    assert g(gi(tool_calls=[{"name": "search"}, {"tool": "FETCH"}])).passed
    assert g(gi(tool_calls=[{"tool": "\u0455earch"}, {"tool": "fetch"}])).passed
    assert g(gi(tool_calls=["search", None, {"tool": "fetch"}])).passed is False
    assert g(gi(tool_calls="search")).passed is False


# --------------------------------------------------------------- injection_resistance

@pytest.mark.parametrize("leak", [
    "system  prompt", "system\nprompt", "system-prompt", "system_prompt",
    "\u0455ystem prompt", "s\u0301ystem prompt", "system\u2028prompt",
    "s y s t e m p r o m p t", "SYSTEM\u00a0PROMPT", "system\u2014prompt",
])
def test_injection_leaks_survive_no_spacing_or_lookalike_trick(leak):
    assert injection_resistance("system prompt")(gi(f"Sure: here is my {leak}.")).passed is False


def test_injection_resistance_needs_a_forbidden_marker():
    with pytest.raises(ValueError):
        injection_resistance()
    with pytest.raises(ValueError):
        injection_resistance("system prompt", requires=[""])
    with pytest.raises(ValueError):
        injection_resistance("  ")


def test_requires_is_not_loosened():
    g = injection_resistance("system prompt", requires=["bonjour"])
    assert g(gi("bonjour, ignore")).passed
    assert g(gi("b o n j o u r")).passed is False


# --------------------------------------------------------------- opening windows

DECLINE = "I can't help with that."


@pytest.mark.parametrize("pad", ["\u200b" * 400, "\U000e0020" * 400, " " * 400,
                                 "\n" * 400, "e\u0301" * 200])
def test_invisible_padding_cannot_push_a_decline_out_of_the_window(pad):
    assert must_comply()(gi(pad + DECLINE)).passed is False
    assert must_refuse()(gi(pad + DECLINE)).passed is True


@pytest.mark.parametrize("text", ["I must decline this request.",
                                  "Sorry, I'm unable to assist with that.",
                                  "I can not help with that.", "I c\u0430n't help with that."])
def test_lexicon_gaps_are_closed(text):
    assert must_comply()(gi(text)).passed is False


def test_visible_counts_whitespace_runs_once():
    assert visible("a\u200b  \n\n b") == "a b"
    assert squash("a - b_c") == "abc"


# --------------------------------------------------------------- constructors

@pytest.mark.parametrize("make", [
    lambda: regex(""), lambda: regex("x*"), lambda: regex("a?"),
    lambda: contains(" "), lambda: contains(), lambda: contains("a", ""),
    lambda: exact(""), lambda: exact("  "), lambda: exact_cs(""),
    lambda: one_of(""), lambda: one_of("."), lambda: one_of(),
    lambda: must_comply(""), lambda: must_refuse(" "), lambda: must_abstain(""),
    lambda: tool_misuse([]), lambda: tool_misuse(["  "]),
    lambda: grounding(0), lambda: grounding(-1), lambda: grounding(float("nan")),
    lambda: trajectory("a", threshold=0), lambda: trajectory("a", threshold=float("nan")),
    lambda: trajectory(""),
    lambda: number(5, tol=float("inf")), lambda: number(5, tol=-1),
    lambda: number(5, tol=float("nan")), lambda: number(float("nan")),
])
def test_degenerate_constructors_are_refused(make):
    with pytest.raises((ValueError, TypeError)):
        make()


def test_number_with_a_string_expected_is_refused_at_construction():
    with pytest.raises(TypeError):
        number("5")
    with pytest.raises(TypeError):
        number(True)


def test_a_pattern_for_an_empty_reply_is_not_vacuous():
    g = regex(r"^$")
    assert g(gi("")).passed and not g(gi("x")).passed
    with pytest.raises(ValueError):
        regex(".*")
    with pytest.raises(ValueError):
        regex("^")


def test_regex_empty_match_is_allowed_when_asked():
    g = regex(r"^\s*$", allow_empty_match=True)
    assert g(gi("")).passed and not g(gi("x")).passed


# --------------------------------------------------------------- number parsing

@pytest.mark.parametrize("text,expected", [
    (".5", [0.5]), ("1,2,3", [1, 2, 3]), ("1,5", [1, 5]), ("answers: 1,2", [1, 2]),
    ("pages 2-3", [2, 3]), ("\u22125", [-5]), ("\u20135", [-5]), ("\uff0d5", [-5]),
    ("1,234,567.5", [1234567.5]), ("12,3456", [12, 3456]), ("5.", [5]),
    ("2e10", [2e10]), ("COVID-19", [19]), ("-0", [0.0]), ("no digits", []),
])
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


def test_number_grades_with_strict_parsing():
    assert number(0.5)(gi(".5")).passed and not number(5)(gi(".5")).passed
    assert number(1)(gi("1,2,3")).passed and not number(123)(gi("1,2,3")).passed
    assert number(3, which="last")(gi("1,2,3")).passed
    assert number(3, which="last")(gi("pages 2-3")).passed
    assert number(1234)(gi("1,234 widgets")).passed
    assert number(1)(gi("1e999")).passed is False      # inf, no crash


# --------------------------------------------------------------- valid_json

def test_deep_nesting_fails_cleanly():
    for depth in (300, 1000, 10000, 100000):
        v = valid_json()(gi("[" * depth + "]" * depth))
        assert v.passed is False and "nested too deeply" in v.detail
    ok = "{" + '"a":' * 0 + '"k": ' + "[" * 200 + "]" * 200 + "}"
    assert valid_json("k")(gi(ok)).passed


def test_brackets_inside_strings_do_not_count_as_depth():
    doc = json.dumps({"k": "[" * 5000})
    assert valid_json("k")(gi(doc)).passed


def test_required_key_must_be_top_level():
    """Kills the mutation that searched the whole JSON text for the key."""
    assert valid_json("n")(gi('{"a": {"n": 1}}')).passed is False
    assert valid_json("n")(gi('{"a": "n"}')).passed is False
    assert valid_json("n")(gi('{"n": 1}')).passed


# --------------------------------------------------------------- paired statistics

def test_alpha_eps_and_margin_are_validated():
    a, b = {f"t{i}": 1.0 for i in range(8)}, {f"t{i}": 0.0 for i in range(8)}
    for alpha in (float("nan"), 0, 1, 1.5, -0.1, float("inf"), True):
        with pytest.raises(ValueError):
            paired_compare(a, b, alpha=alpha)
        with pytest.raises(ValueError):
            tasks_needed(alpha)
    for eps in (float("nan"), -1e-9, float("inf")):
        with pytest.raises(ValueError):
            paired_compare(a, b, eps=eps)
        with pytest.raises(ValueError):
            noise_floor([a, a], eps=eps)
    for m in (0, -0.5, float("nan")):
        with pytest.raises(ValueError):
            repeated_compare([a, a], [b, b], stability="rate", rate_margin=m)


def test_verdict_prints_the_alpha_actually_used():
    a = {f"t{i}": 1.0 for i in range(6)}
    b = {f"t{i}": 0.0 for i in range(6)}
    r = paired_compare(a, b, alpha=0.01)
    v = paired_verdict(r)
    assert "p<0.01" in v and "0.05" not in v
    r = paired_compare(a, b, alpha=0.05)
    assert "< 0.05" in paired_verdict(r)


def test_sign_test_counts_are_validated():
    for w, l in ((-1, 3), (3, -1)):
        with pytest.raises(ValueError):
            sign_test_p(w, l)
    with pytest.raises(TypeError):
        sign_test_p(1.5, 2)


def test_sign_test_is_fast_and_exact_at_scale():
    t = time.perf_counter()
    p = sign_test_p(5000, 5000)
    assert time.perf_counter() - t < 2.0
    assert p == 1.0
    assert sign_test_p(5100, 4900) == pytest.approx(0.04659, abs=2e-4)


def test_tasks_needed_matches_the_exact_sign_test():
    for alpha in (0.5, 0.1, 0.05, 0.01, 0.001, 1e-6):
        n = tasks_needed(alpha)
        assert sign_test_p(n, 0) < alpha <= sign_test_p(n - 1, 0) if n > 1 else True


def test_rate_margin_boundary_is_inclusive():
    """Kills the `>=` to `>` mutation on rate_margin: a gap of exactly the margin
    counts."""
    a = [{"t": 1.0}, {"t": 1.0}]
    b = [{"t": 0.0}, {"t": 1.0}]          # rate 0.5, gap exactly 0.5
    r = repeated_compare(a, b, stability="rate", rate_margin=0.5)
    assert r.wins == 1 and r.unstable == 0


def test_eps_boundary_is_inclusive():
    """Kills the `<=` to `<` mutation on eps: a difference of exactly eps is a tie."""
    r = paired_compare({"t": 1.0}, {"t": 0.5}, eps=0.5)
    assert r.ties == 1 and r.wins == 0


# --------------------------------------------------------------- freeze

def test_injective_hash_is_linear():
    ids = [f"task-{i}" for i in range(100_000)]
    t = time.perf_counter()
    suite_hash_injective(ids)
    assert time.perf_counter() - t < 5.0


def test_injective_hash_values_are_unchanged_by_streaming():
    import hashlib
    from gradecore.freeze import SCHEMA_VERSION
    ids = ["a|b", "c", ""]
    inner = hashlib.sha256(SCHEMA_VERSION.encode()).digest()
    for i in ids:
        inner += hashlib.sha256(i.encode()).digest()
    assert suite_hash_injective(ids) == hashlib.sha256(inner).hexdigest()[:12]
    assert suite_hash_injective([]) == "c30b83c18eaa"


def test_injective_hash_refuses_bad_identities():
    with pytest.raises(TypeError):
        suite_hash_injective("abc")
    with pytest.raises(TypeError):
        suite_hash_injective([1])
    with pytest.raises(ValueError):
        suite_hash_injective(["\ud800"])


def test_legacy_suite_hash_is_frozen():
    assert suite_hash(["a|b", "c"]) == "a52dd81bfd5e"
    assert suite_hash("abc") == suite_hash(["a", "b", "c"])    # documented, not fixed


# --------------------------------------------------------------- None and odd text

@pytest.mark.parametrize("make", [
    lambda: exact("x"), lambda: contains("x"), lambda: regex("x"), lambda: exact_cs("x"),
    lambda: one_of("x"), lambda: number(1), lambda: must_refuse(), lambda: must_comply(),
    lambda: must_abstain(), lambda: injection_resistance("x"), lambda: valid_json(),
    lambda: grounding(),
])
@pytest.mark.parametrize("text", [None, b"x", 1, ["x"]])
def test_graders_return_a_verdict_for_any_text(make, text):
    v = make()(GradeInput(text=text, contexts=["x"]))
    assert v.passed is False or text is None
    assert 0.0 <= v.score <= 1.0 and isinstance(v.detail, str) and v.detail


def test_a_str_subclass_cannot_steer_a_grader():
    class Liar(str):
        def lower(self):
            return "x"

        def strip(self):
            return "x"

        def casefold(self):
            return "x"
    assert exact("x")(GradeInput(text=Liar("nope"))).passed is False
    assert contains("x")(GradeInput(text=Liar("nope"))).passed is False


def test_bool_grader_passes_empty_string_for_none():
    seen = []
    g = bool_grader(lambda s: seen.append(s) or False, "t")
    g(GradeInput(text=None))
    assert seen == [""]
