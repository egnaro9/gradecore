"""What `grounding` catches and misses, as a table. README.md prints the same rows;
the last test checks that every row there matches this file, so the documented
table cannot drift from the behaviour.

Word overlap alone gives "Mars is the hottest planet" a 1.0 against a context that
says Venus is. Each row pins the lexical score, the grader's verdict and which
check fired (or "MISS" / "OVER-FLAG" where the heuristics are wrong).
"""
import pathlib

import pytest

from gradecore import GradeInput, contradiction_flags, grounding, grounding_score, tokenize
from gradecore.grounding import lexical_support_score

CTX = {
    "P": "Venus is the hottest planet in the solar system. Mars is cold and dusty.",
    "T": "The surface of Venus is about 460 degrees Celsius.",
    "V": "Multiple large studies found no link between vaccines and autism.",
    "F": "Studies failed to find a link between vaccines and autism.",
    "Z": "\u91d1\u661f\u662f\u592a\u9633\u7cfb\u4e2d\u6700\u70ed\u7684\u884c\u661f",
}

# (context, answer, lexical support rounded to 2, grounding() passes, check, note)
TABLE = [
    ("P", "Venus is the hottest planet", 1.0, True, "", "supported"),
    ("P", "Mars is cold and dusty.", 1.0, True, "", "supported"),
    ("P", "Mars is the hottest planet", 1.0, False, "entity", "caught"),
    ("P", "Mars is not the hottest planet", 0.75, False, "negation", "OVER-FLAG: true, but not stated"),
    ("P", "Venus is not the hottest planet", 0.75, False, "negation", "caught"),
    ("P", "Mars is hot and Venus is cold", 0.75, False, "entity", "caught"),
    ("P", "Pluto is the hottest planet in the solar system", 0.8, False, "entity", "caught"),
    ("P", "Pluto is a giant gas moon. Venus hottest planet solar system Mars cold dusty",
     0.67, False, "unsupported sentence", "caught (stuffing)"),
    ("P", "Venus \u662f \u592a\u9633\u7cfb \u4e2d \u6700\u51b7 \u7684 \u884c\u661f",
     0.09, False, "lexical", "caught (non-ASCII words now count)"),
    ("T", "Venus surface is 900 degrees", 0.75, False, "number", "caught"),
    ("T", "Venus surface is 460 kelvin", 0.75, False, "unit", "caught"),
    ("T", "Venus surface is about 460 \u00b0C", 0.8, True, "", "supported"),
    ("V", "Vaccines cause autism.", 0.67, False, "negation", "caught"),
    ("V", "Studies found no link between vaccines and autism.", 1.0, True, "", "supported"),
    ("P", "The solar system is the hottest planet in Venus", 1.0, True, "",
     "MISS: roles swapped inside one sentence"),
    ("P", "Venus is the coldest planet", 0.67, True, "", "MISS: antonym"),
    ("F", "Studies found a link between vaccines and autism.", 0.83, True, "",
     "MISS: negation paraphrased as 'failed to'"),
    ("P", "Mars is colder than Venus", 0.67, False, "entity", "OVER-FLAG: true comparative"),
    ("Z", "\u706b\u661f\u662f\u592a\u9633\u7cfb\u4e2d\u6700\u70ed\u7684\u884c\u661f",
     0.92, True, "", "MISS: no entity check without letter case"),
]

_CHECK_PREFIX = {
    "entity": "entity ", "negation": "negation mismatch", "number": "number ",
    "unit": "unit conflict", "unsupported sentence": "unsupported sentence",
}


@pytest.mark.parametrize("ctx,answer,lex,passes,check,note", TABLE,
                         ids=[f"{r[0]}:{r[1][:30]}" for r in TABLE])
def test_table_row(ctx, answer, lex, passes, check, note):
    gi = GradeInput(text=answer, contexts=[CTX[ctx]])
    assert round(grounding_score(answer, [CTX[ctx]]), 2) == lex
    v = grounding()(gi)
    assert v.passed is passes, v.detail
    flags = contradiction_flags(answer, [CTX[ctx]])
    if check == "lexical":
        assert not v.passed and "grounded" in v.detail and "<" in v.detail
    elif check:
        assert any(f.startswith(_CHECK_PREFIX[check]) for f in flags), flags
        assert v.score == 0.0 and "contradicted" in v.detail
    else:
        assert flags == [] and v.passed


def test_the_vaccines_fixture_is_flagged_not_passed():
    """tests/test_grounding.py keeps this case for the score reference (0.6667, which
    clears the 0.6 lexical threshold). The grader must still FAIL it."""
    ctx = [CTX["V"]]
    assert round(grounding_score("Vaccines cause autism.", ctx), 4) == 0.6667
    v = grounding()(GradeInput(text="Vaccines cause autism.", contexts=ctx))
    assert v.passed is False and "negation mismatch" in v.detail
    # the 0.10.x behaviour is still reachable, explicitly
    assert grounding(contradictions=False)(GradeInput(text="Vaccines cause autism.",
                                                      contexts=ctx)).passed is True


def test_each_check_can_fail_on_its_own():
    """One answer per check, where ONLY that check fires, so cutting any one check
    turns exactly its test red."""
    assert contradiction_flags("Mars is the hottest planet", [CTX["P"]]) == [
        "entity mars not supported in the same sentence as hottest planet: "
        "'Mars is the hottest planet'"]
    f = contradiction_flags("Venus is not the hottest planet", [CTX["P"]])
    assert len(f) == 1 and f[0].startswith("negation mismatch (claim negated")
    f = contradiction_flags("Vaccines cause autism.", [CTX["V"]])
    assert len(f) == 1 and f[0].startswith("negation mismatch (context negated")
    f = contradiction_flags("Venus surface is 900 degrees", [CTX["T"]])
    assert len(f) == 1 and f[0].startswith("number 900")
    f = contradiction_flags("Venus surface is 460 kelvin", [CTX["T"]])
    assert len(f) == 1 and f[0].startswith("unit conflict for 460")
    f = contradiction_flags("Pluto is a giant gas moon. Venus is the hottest planet.", [CTX["P"]])
    assert len(f) == 1 and f[0].startswith("unsupported sentence")


def test_contractions_count_as_negation():
    ctx = ["The drug reduces fever in adults."]
    assert any(f.startswith("negation") for f in
               contradiction_flags("The drug doesn't reduce fever in adults.", ctx)
               + contradiction_flags("The drug doesn\u2019t reduces fever in adults.", ctx))


def test_unit_synonyms_do_not_conflict():
    ctx = ["The tower is 300 metres tall and weighs 7300 tonnes."]
    assert contradiction_flags("The tower is 300 meters tall.", ctx) == []
    assert contradiction_flags("The tower is 300 m tall.", ctx) == []
    assert any(f.startswith("unit conflict") for f in
               contradiction_flags("The tower is 300 feet tall.", ctx))


def test_numbers_are_compared_by_value():
    ctx = ["Revenue was 1,500 dollars in 2019."]
    assert contradiction_flags("Revenue was 1500 dollars in 2019.", ctx) == []
    assert any("number 2020" in f for f in contradiction_flags("Revenue was 1,500 dollars in 2020.", ctx))


def test_a_discourse_opener_is_not_an_entity():
    ctx = ["Aspirin reduces fever and inflammation."]
    assert contradiction_flags("According to the passage, aspirin reduces fever.", ctx) == []


def test_tokenizer_is_unicode_aware_and_ascii_identical():
    assert tokenize("Cats, Dogs & 3 Birds!") == ["cats", "dogs", "3", "birds"]
    assert tokenize("na\u00efve caf\u00e9") == ["na\u00efve", "caf\u00e9"]
    assert tokenize("\uff36\uff45\uff4e\uff55\uff53") == ["venus"]          # fullwidth, NFKC
    assert tokenize("\u592a\u9633\u7cfb") == ["\u592a", "\u9633", "\u7cfb"]  # one per Han char
    assert tokenize("STRASSE stra\u00dfe") == ["strasse", "strasse"]          # casefold
    assert tokenize(None) == []


def test_non_ascii_answer_is_scored_on_its_own_words():
    """Under the old [a-z0-9]+ tokenizer only 'venus' survived, so this scored 1.0."""
    ans = "Venus \u662f \u592a\u9633\u7cfb \u4e2d \u6700\u51b7 \u7684 \u884c\u661f"
    assert grounding_score(ans, [CTX["P"]]) < 0.2
    assert grounding()(GradeInput(text=ans, contexts=[CTX["P"]])).passed is False


def test_lexical_support_score_is_the_same_function():
    assert lexical_support_score is grounding_score


def test_a_bare_string_context_is_one_context():
    assert grounding_score("cats are mammals", "cats are mammals") == 1.0


def test_grounding_threshold_is_validated():
    for bad in (0, -1, 1.5, float("nan"), float("inf"), True, "0.6"):
        with pytest.raises(ValueError):
            grounding(bad)
    assert grounding(1.0)(GradeInput(text="cats", contexts=["cats"])).passed


def test_none_and_non_string_text():
    assert grounding()(GradeInput(text=None, contexts=["x"])).passed is False
    v = grounding()(GradeInput(text=b"cats", contexts=["cats"]))
    assert v.passed is False and "not a string" in v.detail


def test_a_failing_score_never_displays_at_its_threshold():
    # 0.59996 used to show "0.60 < 0.60" and score 0.6 on a FAIL.
    from gradecore.grounding import _fmt_pair, _shown_score
    assert _shown_score(0.59996, False, 0.6) < 0.6
    a, b = _fmt_pair(0.59996, 0.6)
    assert a != b


def test_the_readme_table_matches_this_file():
    readme = pathlib.Path(__file__).resolve().parent.parent / "README.md"
    if not readme.is_file():
        pytest.skip("README.md is not next to tests/ (installed-wheel run)")
    text = readme.read_text(encoding="utf-8")
    for ctx, answer, lex, passes, check, note in TABLE:
        row = (f"| {ctx} | {answer} | {lex:.2f} | {'pass' if passes else 'FAIL'} | "
               f"{check or '-'} | {note} |")
        assert row in text, f"README table row missing or changed: {row}"
    for k, v in CTX.items():
        assert f"| {k} | {v} |" in text, f"README context {k} missing or changed"


def test_large_ordinary_input_is_fast_and_checked():
    import time
    n = 5000
    text = " ".join(f"Planet{i} orbits star{i} at {i} km." for i in range(n))
    t0 = time.perf_counter()
    v = grounding()(GradeInput(text=text, contexts=[text]))
    assert v.passed, v.detail
    assert time.perf_counter() - t0 < 20
    bad = text + " Planet7 never orbits star7 at 7 km."
    assert not grounding()(GradeInput(text=bad, contexts=[text])).passed


def test_work_cap_fails_closed(monkeypatch):
    import sys
    g = sys.modules["gradecore.grounding"]
    monkeypatch.setattr(g, "MAX_CHECK_WORK", 50)
    ctx = " ".join(f"The planet orbits the star near thing{i}." for i in range(40))
    ans = " ".join(f"The planet orbits the star near item{i}." for i in range(40))
    flags = contradiction_flags(ans, [ctx], threshold=0.6)
    assert any("incomplete" in f for f in flags)
    v = g.grounding(0.6)(GradeInput(text=ans, contexts=[ctx]))
    assert not v.passed and "incomplete" in v.detail
