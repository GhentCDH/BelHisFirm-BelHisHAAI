"""The balance date and/or fiscal year in a statement heading, e.g. "Bilan au 31 décembre 1890" (date 1890-12-31),
"Compte de profits et de pertes de l'exercice 1893" (year 1893), "Balans op 30 Juni 1900" (date 1900-06-30)."""

from __future__ import annotations

import re

from .table_cropper import normalize

MONTHS = {
    # French
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7, "aout": 8,
    "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
    # Dutch
    "januari": 1, "februari": 2, "maart": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7, "augustus": 8,
    "september": 9, "oktober": 10, "october": 10, "november": 11, "december": 12,
}
YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
# "31 décembre 1911", "1er juillet 1900", "30 Juni 1900" (after normalize: lower case, no accents, letters and digits)
DATE = re.compile(r"\b(\d{1,2})\s*(?:er|e|ste|de)?\s+(" + "|".join(MONTHS) + r")\s+(1[5-9]\d\d|20\d\d)\b")


def has_year(text: str | None) -> bool:
    return bool(text and YEAR.search(text))


def parse_period(text: str | None) -> dict:
    """ {"year": the year (of the date when there is one, else the last year printed), "date": "YYYY-MM-DD" or
        None} of a heading TEXT; both None without a year. """

    if not text:
        return {"year": None, "date": None}
    plain = " ".join(re.sub(r"[^a-z0-9]+", " ", normalize_keep_digits(text)).split())
    if match := DATE.search(plain):
        day, month, year = int(match.group(1)), MONTHS[match.group(2)], int(match.group(3))
        if 1 <= day <= 31:
            return {"year": year, "date": f"{year:04d}-{month:02d}-{day:02d}"}
    years = YEAR.findall(text)
    return {"year": int(years[-1]) if years else None, "date": None}


def normalize_keep_digits(text: str) -> str:
    """ TEXT in lower case and without accents, digits kept (table_cropper.normalize drops them). """

    return " ".join(normalize(part) if not part.isdigit() else part for part in re.split(r"(\d+)", text))
