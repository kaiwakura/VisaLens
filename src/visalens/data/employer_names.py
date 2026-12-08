"""Employer name normalization.

Government datasets spell the same legal entity many ways ("Google LLC", "GOOGLE, L.L.C.",
"Google Llc."). Normalization only removes formatting noise and legal-form suffixes. It
deliberately keeps words such as SERVICES or TECHNOLOGIES because sibling entities
(e.g. Amazon.com Services LLC vs. Amazon Web Services Inc) file separately and must stay
separate.
"""

from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd

# Legal-form tokens stripped only from the end of a name (after initials are joined,
# so "L.L.C." arrives here as "LLC").
_LEGAL_SUFFIXES: tuple[tuple[str, ...], ...] = tuple(
    tuple(s.split())
    for s in sorted(
        [
            "INC",
            "INCORPORATED",
            "CORP",
            "CORPORATION",
            "CO",
            "COMPANY",
            "LLC",
            "LLP",
            "LP",
            "LTD",
            "LIMITED",
            "LIMTED",
            "PLLC",
            "PC",
            "PA",
            "PLC",
            "NA",
            "GMBH",
            "AG",
            "SA",
            "BV",
            "LLC INC",
            "DBA",
            "AND CO",
            "AND COMPANY",
        ],
        key=lambda s: -len(s.split()),
    )
)
_PREFIXES = ("THE ",)
# Abbreviations that USCIS and DOL records use interchangeably with the full word.
# Applied to the matching key only; display names keep the original spelling.
_ABBREVIATIONS = {
    "SVCS": "SERVICES",
    "SVC": "SERVICE",
    "SERV": "SERVICES",
    "SOLNS": "SOLUTIONS",
    "SOLN": "SOLUTION",
    "TECH": "TECHNOLOGY",
    "TECHS": "TECHNOLOGIES",
    "INTL": "INTERNATIONAL",
    "NATL": "NATIONAL",
    "MGMT": "MANAGEMENT",
    "MGT": "MANAGEMENT",
    "SYS": "SYSTEMS",
    "ASSOC": "ASSOCIATES",
    "ASSN": "ASSOCIATION",
    "UNIV": "UNIVERSITY",
    "CTR": "CENTER",
    "GRP": "GROUP",
    "HOSP": "HOSPITAL",
    "DEPT": "DEPARTMENT",
    "ENGRG": "ENGINEERING",
    "LABS": "LABORATORIES",
    "LAB": "LABORATORY",
    "COMM": "COMMUNICATIONS",
}
_STOPWORDS = {"AND", "OF"}
_PUNCT = re.compile(r"[^A-Z0-9 ]+")
_SPACES = re.compile(r"\s+")
# Text after "DBA" / "D/B/A" is a trade name, not the legal entity that filed.
_DBA = re.compile(r"\b(D\s*/?\s*B\s*/?\s*A|DOING BUSINESS AS)\b.*$")


def normalize_employer_name(name: object) -> str:
    """Return a canonical key for an employer name, or "" for missing values."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    # DOL files contain HTML entities ("JPMORGAN CHASE &AMP; CO.").
    text = html.unescape(str(name))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.upper().replace("&", " AND ").replace("@", " AT ")
    text = _DBA.sub("", text)
    # Join dotted abbreviations ("AMAZON.COM" -> "AMAZON COM"), then drop other punctuation.
    text = _PUNCT.sub(" ", text.replace(".", " ").replace("'", ""))
    text = _SPACES.sub(" ", text).strip()
    for prefix in _PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :]
    tokens = _join_initials(text.split())
    stripped = True
    while stripped and len(tokens) > 1:
        stripped = False
        for suffix in _LEGAL_SUFFIXES:
            n = len(suffix)
            if len(tokens) > n and tuple(tokens[-n:]) == suffix:
                tokens = tokens[:-n]
                stripped = True
                break
    tokens = [_ABBREVIATIONS.get(t, t) for t in tokens]
    kept = [t for t in tokens if t not in _STOPWORDS]
    return " ".join(kept or tokens)


def _join_initials(tokens: list[str]) -> list[str]:
    """Merge runs of single letters: ["U", "S"] -> ["US"], ["L", "L", "C"] -> ["LLC"]."""
    out: list[str] = []
    run: list[str] = []
    for token in [*tokens, ""]:
        if len(token) == 1 and token.isalpha():
            run.append(token)
            continue
        if run:
            out.append("".join(run))
            run = []
        if token:
            out.append(token)
    return out


def normalize_series(names: pd.Series) -> pd.Series:
    """Vectorised wrapper that normalizes each unique value once."""
    uniques = pd.Series(names.dropna().unique())
    mapping = dict(zip(uniques, uniques.map(normalize_employer_name), strict=True))
    return names.map(mapping).fillna("").astype("string")


def display_name(raw_names: pd.Series) -> str:
    """Pick the most frequent raw spelling as the human-readable name for an entity."""
    counts = raw_names.dropna().astype(str).map(html.unescape).str.strip().value_counts()
    return str(counts.index[0]) if len(counts) else ""


# USCIS truncated petitioner names to 34 characters through FY2021 and publishes full
# names from FY2022, so "ST JUDE MEDICAL CARDIOLOGY DIVISIO" and "ST JUDE MEDICAL
# CARDIOLOGY DIVISION" are the same petitioner.
USCIS_NAME_LIMIT = 34


def truncated_key(name: object) -> str:
    """Key of a name cut the way older USCIS files cut it ("" if it was not too long)."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    text = html.unescape(str(name)).strip().upper()
    if len(text) <= USCIS_NAME_LIMIT:
        return ""
    return normalize_employer_name(text[:USCIS_NAME_LIMIT])


# Words kept in capitals when a name is shown in normal case.
_KEEP_UPPER = {
    "LLC", "LLP", "LP", "PLLC", "PC", "PA", "USA", "US", "UK", "NA", "II", "III", "IV",
    "IBM", "KPMG", "EY", "HCL", "IT", "AI", "HR", "MD", "NYU", "UCLA", "MIT", "SAP", "GE",
    "HP", "CVS", "UPS", "JP", "DBA", "ATT", "NBC", "CBS", "SUNY", "CUNY", "TCS", "CGI",
}  # fmt: skip
# Brands whose usual spelling no casing rule can recover.
_BRANDS = {
    "JPMORGAN": "JPMorgan", "NVIDIA": "NVIDIA", "ECG": "ECG", "PAYPAL": "PayPal",
    "LINKEDIN": "LinkedIn", "YOUTUBE": "YouTube", "EBAY": "eBay", "IHEARTMEDIA": "iHeartMedia",
    "DOORDASH": "DoorDash", "SALESFORCE.COM": "Salesforce.com", "SERVICENOW": "ServiceNow",
    "ATT": "AT&T", "AMD": "AMD", "EPAM": "EPAM", "NTT": "NTT", "LTI": "LTI",
}  # fmt: skip
_KEEP_LOWER = {"of", "and", "the", "for", "in", "at", "on", "de", "la", "del", "a", "an", "to"}


def _readable_word(word: str, first: bool) -> str:
    core = word.strip(".,()&/")
    if not core:
        return word
    upper = core.upper()
    if upper in _BRANDS:
        return word.upper().replace(upper, _BRANDS[upper])
    if upper in _KEEP_UPPER or any(ch.isdigit() for ch in core):
        return word.upper()
    if not any(ch in "AEIOUY" for ch in upper) and len(upper) <= 4:
        return word.upper()  # initialisms such as "ECG" or "JPM"
    if not first and core.lower() in _KEEP_LOWER:
        return word.lower()

    def cap(part: str) -> str:
        if part.upper().startswith("MC") and len(part) > 3:
            return "Mc" + part[2].upper() + part[3:].lower()
        return part[:1].upper() + part[1:].lower()

    text = "-".join(cap(p) for p in word.split("-"))
    # Keep a possessive "'s" lower case ("Macy's"), capitalize other parts ("O'Neil").
    return re.sub(
        r"'([A-Za-z]+)", lambda m: "'" + (m[1].lower() if m[1].lower() == "s" else cap(m[1])), text
    )


def readable_name(name: object) -> str:
    """Normal capitalization for names stored in capitals ("MICROSOFT CORPORATION").

    Names that already mix cases ("VanCuren Services, Inc.") are kept as written.
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    text = html.unescape(str(name)).strip()
    if text != text.upper():
        return text
    text = re.sub(r"\bU\.? ?S\.?(?= |$)", "US", text)  # "U S" / "U.S." -> "US"
    words = text.split()
    return " ".join(_readable_word(w, i == 0) for i, w in enumerate(words))
