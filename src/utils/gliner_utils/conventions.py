""" Annotation conventions for the person entity types, shared by the gold cleanup (clean_export, --clean-gold) and the
    post-processing of the model output (--strip-titles, --merge-occupation in gliner_schema_eval).

    - An occupation or corporate position is labelled without its article: `receveur`, not `le receveur`.
    - A person is labelled without the title before the name (`Paul Nygh`, not `M. Paul Nygh`); the title is its own
      honorific_title entity, with its period (`M.`, not `M`). The models put the title inside the person span, so it
      is also stripped from their output.
    - Some words always get the same type (LEXICON), whoever annotated them: receveur, propriétaire and notaire are
      occupations; actionnaires, associés, témoins, liquidateurs, ... are corporate positions. Generic mentions in
      statutes ('chaque actionnaire nominatif') are labelled too.
    - corporate_position can be scored as occupation (merged after extraction, the model still predicts both).
"""

import re

ARTICLE = re.compile(r"^(?:(?:le|la|les|un|une|des)\s+|l['’]\s*)", re.IGNORECASE)
ARTICLE_TYPES = {"occupation", "corporate_position"}  # never person: `De Wolf`, `de Laveleye` are names
TITLE = re.compile(r"^(?:m|mm|mme|mlle|me|dr|mr|mrs|baron|chevalier|comte|vicomte|jhr)\.?\s+", re.IGNORECASE)
MERGE = {"corporate_position": "occupation"}
PERSON_TYPES = {"person", "honorific_title", "occupation", "corporate_position"}

# head word (singular, the plural adds s / sen) -> type
LEXICON = {
    **{w: "occupation" for w in ("receveur", "propriétaire", "notaire", "notaris")},
    **{w: "corporate_position" for w in ("actionnaire", "associé", "administrateur", "commissaire", "liquidateur",
                                         "témoin", "mandataire", "scrutateur", "secrétaire", "président", "directeur")},
}
_PLURAL = r"(?:s|sen|e|es)?"
LEXICON_WORD = re.compile(r"(?<![\w-])(" + "|".join(LEXICON) + r")" + _PLURAL + r"(?![\w-])", re.IGNORECASE)


def strip_prefix(pattern: re.Pattern, text: str, start: int) -> tuple[str, int]:
    """ (text, start) without a leading match of `pattern`; unchanged when nothing would be left. """
    match = pattern.match(text)
    if not match or not text[match.end():].strip():
        return text, start
    return text[match.end():], start + match.end()


def strip_article(label: str, text: str, start: int) -> tuple[str, int]:
    return strip_prefix(ARTICLE, text, start) if label in ARTICLE_TYPES else (text, start)


def strip_title(label: str, text: str, start: int) -> tuple[str, int]:
    return strip_prefix(TITLE, text, start) if label == "person" else (text, start)


def lexicon_type(text: str) -> str | None:
    """ The type a span must have when its head word (after an article) is in LEXICON, else None. """
    match = LEXICON_WORD.match(ARTICLE.sub("", text.strip()))
    return LEXICON[match.group(1).lower()] if match else None
