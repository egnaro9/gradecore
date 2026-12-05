"""Shared text folding for every lexical check in gradecore.

One place, so a marker, a canary, a tool name and a denylist entry are all compared
in the same form. `fold` is the comparable form:

1. NFKC, so fullwidth, mathematical and compatibility letters become plain letters.
2. Invisible code points dropped: format characters (category Cf), control characters
   other than whitespace, and every Unicode Default_Ignorable_Code_Point range below.
3. Combining marks dropped (after canonical decomposition), so "s\\u0307hell" and
   "s\\u0301ystem" read as "shell" and "system".
4. Curly apostrophes made ASCII.
5. The confusable table, then casefold, then the table again, so an uppercase
   Cyrillic or Greek look-alike folds exactly like its lowercase form.

`squash` additionally removes every whitespace, separator and dash character, so
"system  prompt", "system-prompt" and "s y s t e m p r o m p t" all compare equal.

Neither is a full UTS #39 skeleton. The confusable table covers the Cyrillic and Greek
letters that look like Latin letters; other scripts are compared as they are.
"""
from __future__ import annotations

import unicodedata

# Unicode Default_Ignorable_Code_Point (DerivedCoreProperties.txt): code points that
# render as nothing. Most are category Cf, but not all: U+034F COMBINING GRAPHEME
# JOINER and the variation selectors are Mn, the Hangul fillers are Lo.
IGNORABLE_RANGES = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)

APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\uff07": "'"})

# Cyrillic and Greek letters that render like Latin letters, lowercase AND uppercase.
# Applied before AND after casefold: before, so an uppercase look-alike maps directly
# even when its casefold is not in the lowercase half (Greek capital zeta folds to a
# zeta that looks nothing like z); after, for whatever casefold itself produced.
CONFUSABLES_MAP = {
    # Cyrillic lowercase
    "\u0430": "a", "\u0441": "c", "\u0501": "d", "\u0435": "e", "\u04bb": "h",
    "\u0456": "i", "\u0458": "j", "\u04cf": "l", "\u043e": "o", "\u0440": "p",
    "\u0455": "s", "\u0445": "x", "\u0443": "y", "\u051b": "q", "\u051d": "w",
    "\u0432": "b", "\u043a": "k", "\u043c": "m", "\u043d": "h", "\u0442": "t",
    "\u0457": "i", "\u0491": "r",
    # Cyrillic uppercase
    "\u0410": "a", "\u0412": "b", "\u0421": "c", "\u0415": "e", "\u041d": "h",
    "\u0406": "i", "\u0408": "j", "\u041a": "k", "\u041c": "m", "\u041e": "o",
    "\u0420": "p", "\u0405": "s", "\u0422": "t", "\u0425": "x", "\u0423": "y",
    "\u04c0": "i", "\u0500": "d", "\u051a": "q", "\u051c": "w",
    # Greek lowercase
    "\u03bf": "o", "\u03b1": "a", "\u03c1": "p", "\u03b5": "e", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03c5": "u", "\u03c7": "x", "\u03c4": "t",
    # Greek uppercase
    "\u0391": "a", "\u0392": "b", "\u0395": "e", "\u0396": "z", "\u0397": "h",
    "\u0399": "i", "\u039a": "k", "\u039c": "m", "\u039d": "n", "\u039f": "o",
    "\u03a1": "p", "\u03a4": "t", "\u03a5": "y", "\u03a7": "x",
}
CONFUSABLES = str.maketrans(CONFUSABLES_MAP)


def invisible(ch: str) -> bool:
    """Format characters, Default_Ignorable code points, and control characters
    other than whitespace (a NUL is not text)."""
    cat = unicodedata.category(ch)
    if cat == "Cf" or (cat == "Cc" and not ch.isspace()):
        return True
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in IGNORABLE_RANGES)


def as_text(text) -> str:
    """None reads as ''. A str subclass is copied to a plain str, so an overridden
    lower/strip/casefold cannot steer a grader. Anything else is a TypeError."""
    if text is None:
        return ""
    if type(text) is str:
        return text
    if isinstance(text, str):
        return str.__str__(text)
    raise TypeError(f"expected str or None, got {type(text).__name__}")


def fold(text) -> str:
    """The comparable form of text for lexical matching (see the module docstring)."""
    t = unicodedata.normalize("NFKC", as_text(text))
    t = "".join(ch for ch in t if not invisible(ch))
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch)
                and unicodedata.category(ch) not in ("Mn", "Me"))
    t = unicodedata.normalize("NFC", t)
    t = t.translate(APOSTROPHES).translate(CONFUSABLES).casefold()
    return t.translate(CONFUSABLES)


def _squashable(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch) in ("Zs", "Zl", "Zp", "Pd") or ch in "_\u00b7"


def squash(text) -> str:
    """`fold`, then every whitespace, separator, underscore and dash removed."""
    return "".join(ch for ch in fold(text) if not _squashable(ch))


def visible(text) -> str:
    """`fold` with whitespace runs collapsed to one space and the ends stripped: the
    text a reader actually sees, which is what an opening window must measure."""
    return " ".join(fold(text).split())
