"""Pure text preprocessing functions (shared by training and prediction)."""
from __future__ import annotations

import re

import ftfy
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Typographic apostrophes/quotes (curly + straight) are removed so "couldn t"
# (Fake style), "couldnâ€™t" (True mojibake) and "couldn't" all normalise alike.
_QUOTES = re.compile("[‘’‚‛′`´'“”„‟″\"]")
_DASHES = re.compile("[‐‑‒–—―−]")
_WS = re.compile(r"\s+")

_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z .,/'\-]{0,60}\(Reuters\)\s*[-–—]\s*")
# Class-specific formatting artifacts (ID2). Probe evidence: missing space after a full stop in
# 98.5% of Fake vs 0.9% of Real docs; spaced hyphen " - " in 27% of Real vs 0% of Fake;
# bracketed all-caps tag such as "(VIDEO)" in 33% of Fake titles vs 0% of Real.
# Applied after the dateline substitution (which needs the dash) and before lowercasing.
_MISSING_SPACE = re.compile(r"(?<=[a-z])\.(?=[A-Z])")
_SPACED_DASH = re.compile(r"\s+-\s+")
_CAPS_TAG = re.compile(r"[\(\[]\s*[A-Z0-9][A-Z0-9 ,'&/!-]*[\)\]]")
_REUTERS = re.compile(r"\breuters\b", re.IGNORECASE)
_URL = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+")
_HANDLE = re.compile(r"@\w+")
_TRAILER = re.compile(r"(Featured|Photo|Image)\s+(image|by|via)[^.]*$", re.IGNORECASE)
_DIGITS = re.compile(r"\d")
_NONLETTER = re.compile(r"[^a-z\s]")


def fix_encoding(s: str) -> str:
    return ftfy.fix_text(s)


def normalize_punct(s: str) -> str:
    # Replace with a space (not delete) so "Trump's" == Fake.csv's "Trump s".
    s = _QUOTES.sub(" ", s)
    s = _DASHES.sub("-", s)
    return _WS.sub(" ", s).strip()


def strip_leaky_patterns(s: str, normalize_artifacts: bool = True) -> str:
    s = _DATELINE.sub("", s)
    if normalize_artifacts:
        s = _MISSING_SPACE.sub(". ", s)
        s = _SPACED_DASH.sub(" ", s)
        s = _CAPS_TAG.sub(" ", s)
    s = _REUTERS.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _HANDLE.sub(" ", s)
    s = _TRAILER.sub("", s)
    return _WS.sub(" ", s).strip()


def basic_clean(s: str) -> str:
    s = s.lower()
    s = _DIGITS.sub("0", s)
    return _WS.sub(" ", s).strip()


def full_clean(s: str) -> str:
    s = basic_clean(s)
    s = _NONLETTER.sub(" ", s)
    toks = [t for t in s.split() if len(t) >= 2 and t not in ENGLISH_STOP_WORDS]
    return " ".join(toks)


def build_document(title: str, text: str, mode: str = "title+text") -> str:
    if mode == "text":
        return text
    if mode == "title":
        return title or ""
    if mode == "title+text":
        return f"{title}. {text}".strip() if title else text
    raise ValueError(f"unknown mode {mode!r}")


def clean_field(s: str, normalize_artifacts: bool = True) -> str:
    """ftfy -> punctuation normalisation -> leak stripping (not lowercased).

    normalize_artifacts=False switches off the ID2 class-specific artifact patterns (ablation only).
    """
    return strip_leaky_patterns(normalize_punct(fix_encoding(s or "")), normalize_artifacts)


def prepare_from_clean(title_clean: str, text_clean: str, mode: str = "title+text",
                       full: bool = False) -> str:
    """Build the model document from already-cleaned (clean_field) fields."""
    doc = build_document(title_clean, text_clean, mode)
    return full_clean(doc) if full else basic_clean(doc)


def prepare_document(title: str, text: str, mode: str = "title+text",
                     full: bool = False) -> str:
    """Single entry point used by training AND predict.py (raw title/text in)."""
    return prepare_from_clean(clean_field(title), clean_field(text), mode, full)
