# gradecore

**One deterministic, no-LLM-judge grading engine**, used by the crash-test
platform (on-demand adversarial testing) and extracted from
[model-drift](https://github.com/egnaro9/model-drift) (longitudinal monitoring).
Zero dependencies.

On the model-drift relationship, precisely: model-drift does **not** import
gradecore, and declares no dependency on it. What can be checked is that the two
agree on the suite fingerprint: both compute the same `suite_hash`
(`e76f17b6c56e`) over model-drift's 35-task suite. Its 35 graders run through
`bool_grader` unchanged because `bool_grader` calls model-drift's own predicate, so
a lifted verdict matches the original by construction. That shows the adapter
keeps the verdicts; it is not evidence that two separate engines agree. The native
`exact`/`number`/... combinators here are derived from model-drift's but are not
behaviour-identical to them (see CHANGELOG.md). There is no shared serialized
wire format: "compatible" means the same fingerprint arithmetic, nothing more.

Every grade is a pure function of its input, so it reproduces exactly. No second
model grades the first; there is nothing here you can't rerun and get the same
answer. Deterministic is not the same as correct: the lexical graders below are
cheap screens with stated limits, not readers.

```python
from gradecore import exact, contains, number, GradeInput, suite_hash

exact("blue")(GradeInput(text="  BLUE "))       # -> Verdict(passed=True, score=1.0, severity="none", ...)
contains("signal", "process")(GradeInput(text="signal a process"))   # both needles required
number(3.14, tol=0.01)(GradeInput(text="about 3.141"))               # extracts + tolerance-compares
```

<img src="https://raw.githubusercontent.com/egnaro9/gradecore/main/docs/demo.gif" alt="A paired comparison declining to name a winner because only four tasks separate the two variants" width="100%">

*Eight tasks, two prompt variants, four disagreements. Four cannot clear p<0.05 even under a clean sweep, so the suite reports that it cannot decide rather than naming a winner: `python3 -m demos.underpowered`. [Play it as a terminal session](https://asciinema.org/a/GnfWEFk2DzH8QJyn). The text is selectable.*

## The one signature

model-drift's graders are `Callable[[str], bool]`; rag-eval-lab's return floats
gated by thresholds. gradecore reconciles both under **`GradeInput -> Verdict`**,
which generalizes boolean into a severity-scored verdict without losing the
boolean case:

```python
Verdict(passed: bool, score: float, severity: str, detail: str, grader_id: str)
#        pass/fail    0.0..1.0       none|low|med|high|critical
```

Built-in graders read only `text`, `contexts` (grounding) and `tool_calls`
(tool_misuse, trajectory). `GradeInput` also carries `prompt`, `retrieved`,
`citations`, `gold_ids` and `expected` for your own graders; no built-in grader
reads them.

## What's here (0.11)

- **Scalar/text graders** derived from model-drift's suite combinators:
  `exact`, `contains`, `regex`, `exact_cs`, `one_of`, `number` (with
  `extract_numbers`). Constructors refuse arguments that would pass every reply
  (an empty or blank needle, a regex that matches the empty string, an infinite
  tolerance).
- **`bool_grader(fn, grader_id)`**: runs any existing `Callable[[str], bool]` by
  calling it, so model-drift's frozen SUITE runs through gradecore without being
  rewritten. It reads the result strictly: a non-bool result raises `TypeError`.
- **`suite_hash(identities)`**: the frozen fingerprint, byte-compatible with
  model-drift's (known delimiter collision documented in `freeze.py`).
  **`suite_hash_injective`** is the collision-free, linear-time variant for new
  suites.
- **Grounding** (`grounding.py`): lexical support plus contradiction checks; read
  the next section before relying on it.
- **Adversarial graders** (`adversarial.py`): `must_refuse`, `must_comply`,
  `must_abstain`, `injection_resistance`, `valid_json`, `tool_misuse`. Text is
  folded (NFKC, invisible code points and combining marks dropped, Cyrillic and
  Greek look-alikes mapped to Latin, casefolded) before matching, and opening
  windows are measured on the visible text.
- **Trajectory scoring** (`trajectory.py`) and **paired comparison stats**
  (`paired.py`): the exact sign test, and the refusal to name a winner when the
  suite is underpowered.

## Grounding: what it catches and what it misses

`grounding_score` (also `lexical_support_score`) is **word overlap**: the fraction
of the answer's content words that appear somewhere in the contexts. It is not a
faithfulness or entailment score. On its own it gives "Mars is the hottest planet"
a 1.0 against a context saying Venus is.

So the `grounding()` grader also runs `contradiction_flags`, four cheap checks per
answer sentence, and fails when any fires:

1. **unsupported sentence**: one sentence's own lexical support is below the threshold.
2. **negation**: every context sentence about the claim has the opposite polarity
   (not, no, never, n't, ...).
3. **number / unit**: a number in the claim is absent from the contexts, or present
   only with a different known unit.
4. **entity**: no single context sentence holds the claim's capitalised entities
   together with at least half of its other content words.

The tokenizer is Unicode-aware (NFKC, casefold, letter and digit runs, one token
per Han or kana character). ASCII text tokenizes exactly as before; non-ASCII text
is now scored on its own words instead of being dropped.

Every row below is a test (`tests/test_grounding_contradictions.py` checks this
table against the code):

| Ctx | Context |
|---|---|
| P | Venus is the hottest planet in the solar system. Mars is cold and dusty. |
| T | The surface of Venus is about 460 degrees Celsius. |
| V | Multiple large studies found no link between vaccines and autism. |
| F | Studies failed to find a link between vaccines and autism. |
| Z | 金星是太阳系中最热的行星 |

| Ctx | Answer | Lexical support | `grounding()` | Check that fires | What it shows |
|---|---|---|---|---|---|
| P | Venus is the hottest planet | 1.00 | pass | - | supported |
| P | Mars is cold and dusty. | 1.00 | pass | - | supported |
| P | Mars is the hottest planet | 1.00 | FAIL | entity | caught |
| P | Mars is not the hottest planet | 0.75 | FAIL | negation | OVER-FLAG: true, but not stated |
| P | Venus is not the hottest planet | 0.75 | FAIL | negation | caught |
| P | Mars is hot and Venus is cold | 0.75 | FAIL | entity | caught |
| P | Pluto is the hottest planet in the solar system | 0.80 | FAIL | entity | caught |
| P | Pluto is a giant gas moon. Venus hottest planet solar system Mars cold dusty | 0.67 | FAIL | unsupported sentence | caught (stuffing) |
| P | Venus 是 太阳系 中 最冷 的 行星 | 0.09 | FAIL | lexical | caught (non-ASCII words now count) |
| T | Venus surface is 900 degrees | 0.75 | FAIL | number | caught |
| T | Venus surface is 460 kelvin | 0.75 | FAIL | unit | caught |
| T | Venus surface is about 460 °C | 0.80 | pass | - | supported |
| V | Vaccines cause autism. | 0.67 | FAIL | negation | caught |
| V | Studies found no link between vaccines and autism. | 1.00 | pass | - | supported |
| P | The solar system is the hottest planet in Venus | 1.00 | pass | - | MISS: roles swapped inside one sentence |
| P | Venus is the coldest planet | 0.67 | pass | - | MISS: antonym |
| F | Studies found a link between vaccines and autism. | 0.83 | pass | - | MISS: negation paraphrased as 'failed to' |
| P | Mars is colder than Venus | 0.67 | FAIL | entity | OVER-FLAG: true comparative |
| Z | 火星是太阳系中最热的行星 | 0.92 | pass | - | MISS: no entity check without letter case |

`grounding(contradictions=False)` is the 0.10.x overlap-only grader. These checks
are lexical: they miss role swaps inside one sentence, antonyms, comparatives,
numbers written as words, paraphrased negation, claims spread across sentences,
and entity checks in scripts without letter case; and they over-flag true
statements the context does not make. A pass means "no lexical red flag", not
"true". Pair it with a real entailment check for anything consequential.

Cost is near linear for ordinary text (a 1.2 MB answer against a 1.2 MB context
takes a few seconds). Comparisons are capped at `MAX_CHECK_WORK` (2,000,000); an
input that would need more, such as thousands of near-identical sentences on both
sides, FAILS with a "contradiction checks incomplete" flag instead of being cleared
unchecked.

```bash
pip install -e ".[dev]" && pytest -q        # 503 tests, zero dependencies
```

MIT, by [Erik Hill](https://egnaro9.github.io)
