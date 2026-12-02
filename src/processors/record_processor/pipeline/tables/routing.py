"""Decides what kind of table a transcription is (schema.TABLE_KINDS), so it is structured with the prompt and
schema of that kind only (vllm_client.structure_transcription).

First the rules below, from the table's title and its OCR text. A table they can't place is classified by the vLLM
model with a small prompt of its own (vllm_client.classify_transcription). Either way the decision and its reason
are kept in the table's JSON under "table_kind".
"""

from __future__ import annotations

import re

from .table_cropper import normalize

# Words of a financial statement's title (compared as in table_cropper.normalize), e.g. "ACTIF.", "Bilan au 31 ..."
STATEMENT_TITLE_WORDS = [
    "actif", "passif", "debit", "credit", "doit", "avoir", "bilan", "profits", "pertes", "repartition", "situation",
    "actief", "passief", "debet", "balans", "winst en verlies", "verlies en winst", "verliesrekening", "winstrekening",
]  # "profits" and "pertes" each on their own: OCR reads "profils et pertes" too
# Words of a shareholder register's title, e.g. "Liste des actionnaires nominatifs au 31 décembre 1911."
REGISTER_TITLE_WORDS = ["actionnaires", "actionnaire", "souscripteurs", "aandeelhouders", "aandeelhouder", "inschrijvers"]

# A line with shares: "trente-six actions", "500 actions", "aandeelen" (not obligations or parts: accounts have those too)
SHARES = re.compile(r"\b(actions?|aandee?len|aandeel)\b", re.IGNORECASE)
# A line that starts like a person or a numbered entry: "M. ", "MM. ", "Mme ", "1. M. ", "De heer "
PERSON = re.compile(r"^\s*(\d+[.°)]\s*)?(m\.|mm\.|mme|mlle|mr\.?|mevr|dhr|de heer|madame|monsieur)\s", re.IGNORECASE)
# A line ending in an amount with centimes: "2,232 60", "26,000 »", "fr. 631 82"
AMOUNT = re.compile(r"\d[\d,.]*\s+(\d{2}|»)\s*$")
# A printed currency, as financial statements have at their first amount and total ("fr. 631 82", "Fr. 3,022 26")
CURRENCY = re.compile(r"(^|\s)(fr|frs|francs|fl|mk)\.?\s+\d", re.IGNORECASE)


def _has_word(text: str, words: list[str]) -> str | None:
    """ The first of WORDS that TEXT contains as whole words (both normalized), None if none. """

    plain = f" {normalize(text)} "
    return next((word for word in words if f" {normalize(word)} " in plain), None)


def classify_by_rules(title: str | None, text: str) -> tuple[str | None, str]:
    """ (kind, reason) for a table with this TITLE (None when it has none; "NO TITLE FOUND" from older runs counts as none) and OCR TEXT; kind is
        None when the rules can't tell, then the model decides. In order:
        1. a statement word (Actif, Passif, Débit, Crédit, Bilan, ...) in the title or the table's first line (a
           caption inside the crop)                                                 -> financial_statement
        2. a title with a register word (actionnaires, aandeelhouders, ...)           -> shareholder_register
        3. at least 2 lines, and a quarter of all lines, naming a person or holding shares, the person marker on
           at least one of them                                                     -> shareholder_register
        4. half of the lines ending in an amount with centimes, none with shares, and a printed currency (a land
           register's "1 69" hectares/ares look like amounts too, and has rules too)  -> financial_statement
    """

    lines = [line for line in text.splitlines() if line.strip() and line.strip() != "---"]
    title = title if title and title != "NO TITLE FOUND" else None
    first_line = lines[0].strip() if lines else ""
    for where, heading in (("title", title), ("first line", first_line if len(first_line.split()) <= 6 else None)):
        if heading and (word := _has_word(heading, STATEMENT_TITLE_WORDS)):
            return "financial_statement", f"{where} {heading!r} has {word!r}"
    if title and (word := _has_word(title, REGISTER_TITLE_WORDS)):
        return "shareholder_register", f"title {title!r} has {word!r}"
    if not lines:
        return None, "no text"

    share_lines = [line for line in lines if SHARES.search(line)]
    person_lines = [line for line in lines if PERSON.match(line)]
    register_lines = {*share_lines, *person_lines}
    if len(register_lines) >= 2 and len(register_lines) >= len(lines) / 4 and person_lines:
        return "shareholder_register", (f"{len(register_lines)} of {len(lines)} lines name a person or hold shares "
                                        f"({len(person_lines)} start with a person)")
    amount_lines = [line for line in lines if AMOUNT.search(line)]
    if len(amount_lines) >= len(lines) / 2 and not share_lines and CURRENCY.search(text):
        return "financial_statement", f"{len(amount_lines)} of {len(lines)} lines end in an amount with centimes, with a printed currency"
    return None, (f"unclear: {len(register_lines)} of {len(lines)} lines with a person or shares, "
                  f"{len(amount_lines)} with an amount with centimes")
