"""Read the phones tier in the Praat long TextGrids shipped with L2-ARCTIC."""

from collections import Counter
from dataclasses import dataclass, field
from functools import cache
import math
import re


ARPABET_39 = tuple(
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY "
    "P R S SH T TH UH UW V W Y Z ZH".split()
)
UNKNOWN_PHONE = "UNK"
ERROR_TYPES = {"s": "substitution", "d": "deletion", "a": "addition"}
NON_SPEECH = {"", "SIL", "SP", "SPN"}
SOURCE_TYPOS = {
    "AH)": "AH", "D_": "D", "ER)": "ER", "V8": "V", "V``": "V", "W`": "W",
    "Y_": "Y", "Z_": "Z",
}

ITEM = re.compile(r"(?m)^[ \t]*item \[\d+\]:[ \t]*$")
PHONE_TIER = re.compile(r'(?m)^[ \t]*name = "phones"[ \t]*$')
INTERVAL_COUNT = re.compile(r"(?m)^[ \t]*intervals: size = (\d+)[ \t]*$")
INTERVAL = re.compile(
    r"(?m)^[ \t]*intervals \[(\d+)\]:[ \t]*\n"
    r"[ \t]*xmin = ([^\n]+)\n"
    r"[ \t]*xmax = ([^\n]+)\n"
    r'[ \t]*text = "((?:[^"]|"")*)"[ \t]*$'
)
PHONE = re.compile(r"([A-Z]+)(?:[012]\*?|\*[012]?)?")


@dataclass(frozen=True)
class Phone:
    symbol: str | None
    disposition: str
    variant: bool = False
    correction: str | None = None

    @property
    def detailed_symbol(self) -> str | None:
        return f"{self.symbol}*" if self.variant else self.symbol


@dataclass
class ParsedPhones:
    canonical: list[str] = field(default_factory=list)
    perceived: list[str] = field(default_factory=list)
    perceived_detailed: list[str] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    error_positions: list[int] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    tokens: Counter = field(default_factory=Counter)


@cache
def map_phone(raw: str) -> Phone:
    token = raw.strip()
    upper = token.upper()
    correction = None
    if upper in NON_SPEECH:
        return Phone(None, "non_speech")
    if upper == "ERR":
        correction = "nonstandard phone case" if token != "err" else None
        return Phone(UNKNOWN_PHONE, "indeterminate", correction=correction)
    if upper in SOURCE_TYPOS:
        correction = "known source typo"
        upper = SOURCE_TYPOS[upper]
    elif token != upper:
        correction = "nonstandard phone case"
    elif re.search(r"\*[012]$", upper):
        correction = "stress digit after variant marker"

    match = PHONE.fullmatch(upper)
    if match:
        base = match[1]
        symbol = "AH" if base == "AX" else base
        if symbol in ARPABET_39:
            return Phone(symbol, "phone", "*" in upper, correction)
    return Phone(None, "unmapped")


def phone_intervals(text: str):
    """Yield time bounds and raw text from the single phones interval tier."""
    tiers = [block for block in ITEM.split(text)[1:] if PHONE_TIER.search(block)]
    if len(tiers) != 1:
        raise ValueError(f"Expected one phones tier, found {len(tiers)}")
    tier = tiers[0]
    count = INTERVAL_COUNT.search(tier)
    intervals = list(INTERVAL.finditer(tier))
    if count is None or int(count[1]) != len(intervals) or not intervals:
        raise ValueError("The phones tier interval count does not match its records")
    for index, match in enumerate(intervals, start=1):
        start, end = float(match[2]), float(match[3])
        if int(match[1]) != index or not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError(f"Invalid phones tier interval {match[1]}")
        yield start, end, match[4].replace('""', '"')


def parse_phones(text: str, *, manual: bool = True) -> ParsedPhones:
    result = ParsedPhones()
    for start, end, raw_label in phone_intervals(text):
        location = {"start_s": start, "end_s": end, "raw_label": raw_label}
        parts = raw_label.split(",")
        tag = parts[-1].strip() if len(parts) == 3 else ""
        kind = ERROR_TYPES.get(tag.lower())
        raw_tokens = parts[:2] if len(parts) == 3 else parts
        sources = [map_phone(token) for token in raw_tokens]
        result.tokens.update(raw_tokens)
        for token, phone in zip(raw_tokens, sources):
            if phone.correction:
                result.issues.append({**location, "issue": phone.correction, "token": token, "fatal": False})
            if phone.disposition == "unmapped":
                result.issues.append({**location, "issue": "unmapped phone", "token": token, "fatal": True})
        if any(phone.disposition == "unmapped" for phone in sources):
            continue

        if len(parts) == 1:
            phone = sources[0]
            if phone.disposition == "non_speech":
                continue
            if phone.disposition == "phone":
                result.canonical.append(phone.symbol)
                if manual:
                    result.perceived.append(phone.symbol)
                    result.perceived_detailed.append(phone.detailed_symbol)
                continue
        elif manual and kind:
            canonical, perceived = sources
            expected_disposition = "non_speech" if kind == "addition" else "phone"
            allowed_perceived = {"non_speech"} if kind == "deletion" else {"phone", "indeterminate"}
            if canonical.disposition == expected_disposition and perceived.disposition in allowed_perceived:
                if tag != tag.lower():
                    result.issues.append({**location, "issue": "nonstandard error tag case", "fatal": False})
                result.error_positions.append(len(result.canonical))
                if kind != "addition":
                    result.canonical.append(canonical.symbol)
                if kind != "deletion":
                    result.perceived.append(perceived.symbol)
                    result.perceived_detailed.append(perceived.detailed_symbol)
                if perceived.disposition == "indeterminate":
                    result.issues.append({**location, "issue": "annotator could not identify perceived phone", "fatal": False})
                result.errors.append({
                    **location, "type": kind, "canonical": canonical.symbol,
                    "perceived": perceived.symbol, "perceived_variant": perceived.variant,
                })
                continue
        result.issues.append({**location, "issue": "label does not match the tier rules", "fatal": True})
    return result
