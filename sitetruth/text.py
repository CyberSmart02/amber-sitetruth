"""Text normalisation used to link the same item across systems.

Speech transcripts say "chiller C H two", labels say "CH-02", the schedule says
"CH-2". All of them must resolve to one key, deterministically.
"""

from __future__ import annotations

import re

_UNITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
}
_SCALES = {"hundred": 100, "thousand": 1000}
_NEGATIONS = {"not", "no", "never", "instead", "longer", "nt", "cancel", "cancelled", "canceled"}


def _is_number_word(tok: str) -> bool:
    return tok in _UNITS or tok in _TENS or tok in _SCALES or tok in _ORDINALS


def words_to_digits(text: str) -> str:
    """'forty five' -> '45', 'level three' -> 'level 3', 'five hundred' -> '500'.

    Only whole runs of number words are converted; other tokens are untouched.
    "oh" counts as zero only inside a run that already started with a number.
    """
    tokens = re.split(r"[\s\-]+", text.strip())
    out: list[str] = []
    total = current = 0
    in_number = False

    def flush() -> None:
        nonlocal total, current, in_number
        if in_number:
            out.append(str(total + current))
        total = current = 0
        in_number = False

    for raw in tokens:
        tok = raw.lower()
        if not tok:
            continue
        if tok == "oh" and not in_number:
            flush()
            out.append(raw)
            continue
        if tok in _ORDINALS:
            current += _ORDINALS[tok]
            in_number = True
            flush()
            continue
        if tok in _UNITS:
            current += _UNITS[tok]
            in_number = True
        elif tok in _TENS:
            current += _TENS[tok]
            in_number = True
        elif tok in _SCALES and in_number:
            scale = _SCALES[tok]
            if scale == 100:
                current = max(current, 1) * 100
            else:
                total += max(current, 1) * scale
                current = 0
        else:
            flush()
            out.append(raw)
    flush()
    return " ".join(out)


def spaced(text: str) -> str:
    """Lowercase, punctuation to spaces, number words to digits, single spaces."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"n't\b", " nt", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    t = words_to_digits(t)
    return re.sub(r"\s+", " ", t).strip()


def compact(text: str) -> str:
    """Spaced form with all spaces removed: 'Chiller C H two' -> 'chillerch2'."""
    return spaced(text).replace(" ", "")


_TAG_RE = re.compile(r"^([A-Z]+)0*(\d+)$")


def canonical_tag(raw: str | None) -> str | None:
    """'CH-02', 'ch 2', 'C H two' -> 'CH-2'. Returns None if it does not look like a tag."""
    if not raw:
        return None
    c = compact(raw).upper()
    m = _TAG_RE.match(c)
    if not m:
        return None
    return f"{m.group(1)}-{int(m.group(2))}"


def canonical_model(raw: str | None) -> str | None:
    if not raw:
        return None
    c = compact(raw)
    return c.upper() or None


def tag_key(tag: str) -> str:
    """Compact key used to look for a tag inside free text: 'CH-2' -> 'ch2'."""
    return compact(tag)


def contains_key(haystack_compact: str, key: str) -> bool:
    """True if key occurs in the compact text and is not followed by another digit.

    Stops 'ch2' from matching inside 'ch20'.
    """
    if not key:
        return False
    if key[-1].isdigit():
        return re.search(re.escape(key) + r"(?!\d)", haystack_compact) is not None
    return key in haystack_compact


def phrase_positions(spaced_text: str, phrase_spaced: str) -> list[int]:
    """Token indices where phrase starts inside spaced text."""
    toks = spaced_text.split()
    ptoks = phrase_spaced.split()
    n = len(ptoks)
    if n == 0:
        return []
    return [i for i in range(len(toks) - n + 1) if toks[i : i + n] == ptoks]


def negated_before(spaced_text: str, token_index: int, window: int = 6) -> bool:
    """True if a negation word appears within `window` tokens before token_index."""
    toks = spaced_text.split()
    lo = max(0, token_index - window)
    return any(t in _NEGATIONS for t in toks[lo:token_index])
