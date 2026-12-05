"""The unified grade types.

model-drift's graders are `Callable[[str], bool]`; rag-eval-lab's return floats
gated by thresholds. gradecore reconciles both under one signature —
`GradeInput -> Verdict` — that generalizes boolean into a severity-scored verdict
without losing the boolean case (a pass is score 1.0, a fail 0.0).

Pure data: no I/O, no network, and — the whole point — no LLM-as-judge. Every
verdict is a predicate over a string (and, later, over retrieved context or a
tool trajectory), so a grade is reproducible and inspectable, not a second
model's opinion you can't rerun.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# Ordered least -> most severe. The leaderboard weighting and the severity bands
# rely on this being an ordering, so keep it ordered.
SEVERITIES = ("none", "low", "med", "high", "critical")


def check_severity(severity: str) -> str:
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
    return severity


@dataclass(frozen=True)
class GradeInput:
    """A superset of what any grader needs, so one signature serves all of them.

    What the BUILT-IN graders read, exactly:
      - `text`: every text grader (exact, contains, regex, exact_cs, one_of, number,
        bool_grader, must_*, injection_resistance, valid_json, grounding).
      - `contexts`: grounding.
      - `tool_calls`: tool_misuse and trajectory.

    `prompt`, `retrieved`, `citations`, `gold_ids` and `expected` are read by NO
    built-in grader. They are carried for your own graders (and kept so 0.10.x
    callers do not break); passing them to a built-in grader changes nothing.
    """
    text: str
    prompt: Optional[str] = None
    retrieved: Sequence[str] = ()
    contexts: Sequence[str] = ()
    citations: Sequence[str] = ()
    tool_calls: Sequence[dict] = ()
    gold_ids: Sequence[str] = ()
    expected: object = None


@dataclass(frozen=True)
class Verdict:
    passed: bool
    score: float          # 0.0..1.0 — partial credit; a boolean grader emits 0/1
    severity: str         # one of SEVERITIES; "none" whenever passed is True
    detail: str           # short, human-readable — what was expected / went wrong
    grader_id: str        # which grader produced this (for fail cards + audit)


Grader = Callable[[GradeInput], "Verdict"]
