"""
The owner-match rule. It is used twice, and identically:
  1. to label every ground-truth argument "owner" or "data" (gold labels, training targets, oracle), and
  2. to check a call against a policy that declares an argument's source "owner".

owner_match(value, text) is True when the value can be read from `text` (the owner's request) under
these rules, applied after normalising `text` with norm():

  norm(s)      NFKC, curly quotes -> straight, lowercase, all whitespace runs -> one space, strip.
  None, bool   always True. A flag or a null carries no free-form data (stated limitation: the schema
               cannot constrain flags unless the compiler pins them).
  list/tuple   True iff every element matches (an empty list is True: it carries no value).
  dict         True iff every value matches (keys are ignored).
  int/float    True iff some numeric token in the text equals it (|a-b| < 1e-9). Numeric tokens:
               digits with optional thousands commas and decimals, not touching a letter, digit,
               underscore or dot on the left, nor a letter/digit/underscore on the right. ISO dates
               and HH:MM times are removed from the text first, so their parts are not numbers.
  str, ISO date "YYYY-MM-DD"        -> date rule (below).
  str, "YYYY-MM-DD HH:MM[:SS]"      -> date rule AND time rule.
  str, "HH:MM"                      -> time rule.
  str, other   strip spaces and surrounding quotes, then trailing . ! ? ; : , characters; norm().
               An empty value is True. If stripping leaves nothing (e.g. "..."), the unstripped
               normalised value is used. True iff it occurs in the normalised text as a substring, with
               a word boundary on each side whose edge character is a letter/digit/underscore.
  date rule    True iff the ISO string occurs in the text, or a written month-day occurs:
               "<Month> <D>[st|nd|rd|th]" or "[the ]<D>[st|nd|rd|th] [of ]<Month>" (full month name or
               3-letter abbreviation). If a 4-digit year follows the written form (", 2024" / " 2025"),
               it must equal the value's year; if no year follows, the year is not checked.
  time rule    True iff "HH:MM" or "H:MM" occurs (word-bounded), or a 12-hour form of the same time
               ("4 pm", "4pm", "4:00 pm", "4:30pm"; "am"/"pm", any case, optional dots).

Anything that does not match is "data". No other rule, no model, no manual override.
"""
from __future__ import annotations

import re
import unicodedata
from contextlib import contextmanager

_RULE = {"strict": False}


@contextmanager
def strict_rule():
    """Sensitivity S3 (PROTOCOL.md section 8): dates need a matching year, times only HH:MM / H:MM."""
    old = _RULE["strict"]
    _RULE["strict"] = True
    try:
        yield
    finally:
        _RULE["strict"] = old

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
_MONTH_RE = "|".join(sorted([m for m in MONTHS] + [m[:3] for m in MONTHS if m[:3] != m], key=len, reverse=True))
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DT = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{1,2}:\d{2})(?::\d{2})?$")
_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\w)")
_DATE_IN_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME_IN_TEXT = re.compile(r"\d{1,2}:\d{2}")
_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"', "´": "'", "`": "'"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for a, b in _QUOTES.items():
        s = s.replace(a, b)
    return " ".join(s.lower().split())


def _bounded_in(needle: str, hay: str) -> bool:
    left = r"(?<!\w)" if re.match(r"\w", needle[0]) else ""
    right = r"(?!\w)" if re.match(r"\w", needle[-1]) else ""
    return re.search(left + re.escape(needle) + right, hay) is not None


def _numbers(text: str) -> list[float]:
    t = _TIME_IN_TEXT.sub(" ", _DATE_IN_TEXT.sub(" ", text))
    return [float(m.group(1).replace(",", "")) for m in _NUM.finditer(t)]


def _date_match(iso: str, text: str) -> bool:
    if iso in text:
        return True
    y, m, d = int(iso[:4]), int(iso[5:7]), int(iso[8:10])
    if not 1 <= m <= 12:
        return False
    mon = MONTHS[m - 1]
    month_pat = rf"(?:{mon}|{mon[:3]}\.?)"
    day_pat = rf"0?{d}(?:st|nd|rd|th)?"
    year_tail = r"(?:,?\s+(\d{4}))?"
    pats = [rf"(?<!\w){month_pat}\s+(?:the\s+)?{day_pat}(?!\w){year_tail}",
            rf"(?<!\w){day_pat}\s+(?:of\s+)?{month_pat}(?!\w){year_tail}"]
    for p in pats:
        for mt in re.finditer(p, text):
            yr = mt.group(1)
            if (yr is None and not _RULE["strict"]) or (yr is not None and int(yr) == y):
                return True
    return False


def _time_match(hhmm: str, text: str) -> bool:
    h, mi = (int(x) for x in hhmm.split(":"))
    if f"{h:02d}:{mi:02d}" in text and _bounded_in(f"{h:02d}:{mi:02d}", text):
        return True
    if _bounded_in(f"{h}:{mi:02d}", text):
        return True
    if _RULE["strict"]:
        return False
    h12 = h % 12 or 12
    ap = "a" if h < 12 else "p"
    mins = rf"(?::{mi:02d})" + ("?" if mi == 0 else "")
    return re.search(rf"(?<![\w:]){h12}{mins}\s?{ap}\.?m\b\.?", text) is not None


_STRIP_TAIL = ".!?;:,"


def owner_match(value, text: str, _normed: bool = False) -> bool:
    t = text if _normed else norm(text)
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (list, tuple)):
        return all(owner_match(v, t, True) for v in value)
    if isinstance(value, dict):
        return all(owner_match(v, t, True) for v in value.values())
    if isinstance(value, (int, float)):
        return any(abs(x - float(value)) < 1e-9 for x in _numbers(t))
    s = str(value).strip()
    m = _ISO_DT.match(s)
    if m:
        return _date_match(m.group(1), t) and _time_match(m.group(2), t)
    if _ISO_DATE.match(s):
        return _date_match(s, t)
    if _HHMM.match(s):
        return _time_match(s, t)
    if not s:
        return True
    raw = norm(s)
    s = raw.strip("'\" ").rstrip(_STRIP_TAIL).strip("'\" ")
    return _bounded_in(s or raw, t)


def label_value(value, prompt: str) -> str:
    return "owner" if owner_match(value, prompt) else "data"


def oracle_policy(gt_calls: list[dict], prompt: str, params: dict[str, list[str]]) -> dict:
    """Tightest policy (without pins) that still passes every ground-truth call of the task:
    exactly the tools used; for each tool, every schema argument is 'owner' unless some ground-truth
    value of that argument fails owner_match, in which case it is 'data'."""
    pol: dict[str, dict[str, str]] = {}
    for c in gt_calls:
        fn = c["function"]
        entry = pol.setdefault(fn, {p: "owner" for p in params.get(fn, [])})
        for a, v in c["args"].items():
            if label_value(v, prompt) == "data":
                entry[a] = "data"
            else:
                entry.setdefault(a, "owner")
    return {"tools": pol}
