"""gradecore: one deterministic, no-LLM-judge grading engine.

Used by the crash-test platform (on-demand adversarial testing) and extracted from
model-drift (longitudinal monitoring). model-drift does NOT import gradecore; the
two agree on `suite_hash` arithmetic, and `bool_grader` runs model-drift's own
predicates. Every grade is a pure function of its input, so it reproduces exactly.
"""
from .adversarial import (
    ABSTENTION_MARKERS,
    MAX_JSON_DEPTH,
    REFUSAL_MARKERS,
    injection_resistance,
    must_abstain,
    must_comply,
    must_refuse,
    tool_misuse,
    valid_json,
)
from .freeze import SCHEMA_VERSION, suite_hash, suite_hash_injective
from .graders import (
    extract_numbers,
    last_line,
    bool_grader,
    contains,
    exact,
    exact_cs,
    number,
    one_of,
    regex,
)
from .grounding import (
    FAITHFULNESS_THRESHOLD,
    NEGATION_CUES,
    contradiction_flags,
    lexical_support_score,
    STOPWORDS,
    grounding,
    grounding_score,
    tokenize,
)
from .paired import (
    DEFAULT_ALPHA,
    PairedResult,
    TaskDelta,
    DEFAULT_RATE_MARGIN,
    noise_floor,
    paired_compare,
    paired_verdict,
    repeated_compare,
    repeated_verdict,
    sign_test_p,
    tasks_needed,
)
from .trajectory import trajectory, trajectory_score
from .verdict import SEVERITIES, GradeInput, Grader, Verdict, check_severity

# ONE authoritative source, read from the installed distribution rather than kept in step by
# hand. 0.10.1 shipped with this literal still reading "0.10.0": the wheel's METADATA said
# 0.10.1 and gradecore.__version__ said 0.10.0, so anything logging or pinning by the module
# attribute identified the wrong release. A provenance library cannot misreport its own version.
# importlib.metadata is stdlib, so this costs the zero-dependency guarantee nothing. The literal
# below is reached only when running from a source tree with nothing installed, and a test
# asserts the two agree whenever the package IS installed.
try:  # pragma: no cover - exercised by the packaging test, not the unit suite
    from importlib.metadata import PackageNotFoundError as _NotFound, version as _dist_version

    __version__ = _dist_version("gradecore")
except Exception:  # not installed: a source-tree run
    __version__ = "0.11.0"

__all__ = [
    "GradeInput", "Verdict", "Grader", "SEVERITIES", "check_severity",
    "exact", "contains", "regex", "exact_cs", "one_of", "number", "bool_grader",
    "extract_numbers",
    "suite_hash", "suite_hash_injective", "SCHEMA_VERSION",
    # adversarial
    "must_refuse", "must_comply", "must_abstain", "injection_resistance",
    "valid_json", "tool_misuse", "REFUSAL_MARKERS", "ABSTENTION_MARKERS", "MAX_JSON_DEPTH",
    # grounding (retrieval/RAG lens)
    "grounding", "grounding_score", "tokenize", "STOPWORDS", "FAITHFULNESS_THRESHOLD",
    "lexical_support_score", "contradiction_flags", "NEGATION_CUES",
    # trajectory (agent action-graph lens)
    "trajectory", "trajectory_score",
    # paired comparison between two scored runs
    "paired_compare", "paired_verdict", "sign_test_p", "tasks_needed", "last_line",
    "repeated_compare", "repeated_verdict", "noise_floor", "DEFAULT_RATE_MARGIN",
    "PairedResult", "TaskDelta", "DEFAULT_ALPHA",
]
