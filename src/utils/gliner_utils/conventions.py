""" Annotation conventions for the person entity types, shared by the gold cleanup (clean_export, --clean-gold) and the
    post-processing of the model output (--strip-titles, --post-rules, --merge-occupation in gliner_schema_eval).

    - An occupation or corporate position is labelled without its determiner: `receveur`, not `le receveur`;
      `administrateurs`, not `deux administrateurs`, `d'administrateurs` or `chaque administrateur`.
    - A person is labelled without the title before the name (`Paul Nygh`, not `M. Paul Nygh`); the title is its own
      honorific_title entity, with its period (`M.`, not `M`). Combined titles are separate entities: `M. le baron` is
      `M.` + `baron` (`le` is not labelled), `Mme veuve` is `Mme` + `veuve`.
    - Some words always get the same type (LEXICON), whoever annotated them: receveur, propriétaire, notaire and public
      offices (bourgmestre, échevin, conseiller) are occupations; actionnaires, associés, témoins, liquidateurs,
      possesseurs, fondateurs, ... are corporate positions. Generic mentions in statutes are labelled too.
    - A role keeps a qualifier that follows it directly (QUALIFIERS): `administrateur délégué`, `mandataire spécial`.
    - corporate_position can be scored as occupation (merged after extraction, the model still predicts both).
"""

import re

_NUMBERS = r"deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|quinze|vingt|cent|\d+"
ARTICLE = re.compile(r"^(?:(?:(?:le|la|les|un|une|des|chaque|aux|au|" + _NUMBERS + r")\s+)|[ld]['’]\s*)+",
                     re.IGNORECASE)
ARTICLE_TYPES = {"occupation", "corporate_position"}  # never person: `De Wolf`, `de Laveleye` are names
TITLE = re.compile(r"^(?:m|mm|mme|mlle|me|dr|mr|mrs|baron|chevalier|comte|vicomte|jhr)\.?\s+", re.IGNORECASE)
TITLE_WORD = re.compile(r"^(?:m|mm|mme|mlle|me|dr|mr|mrs|messieurs|monsieur|madame|mesdames|mademoiselle|veuve|vve|"
                        r"épouse|dame|sieur|sieurs|heer|heeren|mevrouw|weduwe|baron|baronne|chevalier|comte|comtesse|"
                        r"vicomte|marquis|duc|prince|jhr|jonkheer|docteur|maître|abbé|écuyer|ridder)\.?$", re.IGNORECASE)
MERGE = {"corporate_position": "occupation"}
PERSON_TYPES = {"person", "honorific_title", "occupation", "corporate_position"}

# head word (singular; the plural adds s / sen / e / es) -> type
LEXICON = {
    **{w: "occupation" for w in ("receveur", "propriétaire", "notaire", "notaris", "bourgmestre", "échevin", "commissionnaire",
                                 "conseiller")},
    **{w: "corporate_position" for w in ("actionnaire", "associé", "administrateur", "commissaire", "liquidateur",
                                         "témoin", "mandataire", "scrutateur", "secrétaire", "président", "directeur",
                                         "possesseur", "commanditaire", "fondateur", "sociétaire", "souscripteur")},
}
_PLURAL = r"(?:s|sen|e|es)?"
LEXICON_WORD = re.compile(r"(?<![\w-])(" + "|".join(LEXICON) + r")" + _PLURAL + r"(?![\w-])", re.IGNORECASE)
# a word directly after a role that belongs to it (`administrateur délégué`)
QUALIFIERS = re.compile(r"^\s+(délégués?|générale?s?|spéciale?s?|spéciaux|communale?s?|communaux|provinciale?s?|"
                        r"provinciaux|intérimaires?|sortante?s?|suppléante?s?|adjointe?s?|"
                        r"solidaires?|gérante?s?)(?![\w-])", re.IGNORECASE)


def strip_prefix(pattern: re.Pattern, text: str, start: int) -> tuple[str, int]:
    """ (text, start) without a leading match of `pattern`; unchanged when nothing would be left. """
    match = pattern.match(text)
    if not match or not text[match.end():].strip():
        return text, start
    return text[match.end():], start + match.end()


def strip_article(label: str, text: str, start: int) -> tuple[str, int]:
    if label == "organization_name":  # only a lowercase article: `La Royale Belge` keeps its `La`
        return strip_prefix(_NAME_ARTICLE, text, start)
    return strip_prefix(ARTICLE, text, start) if label in ARTICLE_TYPES | _ORG_DETERMINED else (text, start)


_NAME_ARTICLE = re.compile(r"^(?:(?:le|la|les|au|aux|du|des)\s+|[ld]['’]\s*)+")


_ORG_DETERMINED = {"organization_name", "corporate_body", "legal_structure", "office_type"}  # = ORG_TYPES, defined below


def strip_title(label: str, text: str, start: int) -> tuple[str, int]:
    return strip_prefix(TITLE, text, start) if label == "person" else (text, start)


def lexicon_type(text: str) -> str | None:
    """ The type a span must have when its head word (after a determiner) is in LEXICON, else None. """
    match = LEXICON_WORD.match(ARTICLE.sub("", text.strip()))
    return LEXICON[match.group(1).lower()] if match else None


def split_titles(text: str) -> list[tuple[int, int]] | None:
    """ (start, end) offsets within `text` of the separate titles of a combined title (`M. le baron` -> `M.`,
        `baron`), None when it is not only titles (and le / la / l'). """
    words = [(m.start(), m.end()) for m in re.finditer(r"[^\s']+'?", text)]
    if len(words) < 2:
        return None
    titles = []
    for s, e in words:
        word = text[s:e]
        if word.lower() in ("le", "la", "l'", "les"):
            continue
        if word.lower().startswith("l'") and TITLE_WORD.match(word[2:]):
            titles.append((s + 2, e))
        elif TITLE_WORD.match(word):
            titles.append((s, e))
        else:
            return None
    return titles if len(titles) > 1 or (titles and len(words) > 1) else None


def qualifier_end(text: str, end: int) -> int:
    """ The end of a role span extended over a qualifier that directly follows it in the text. """
    match = QUALIFIERS.match(text[end:end + 40])
    return end + match.end() if match else end


_NOT_A_ROLE = re.compile(r"(?:parts?|actions?|titres?|bons?|obligations?)\s+(?:de|d['’])\s*$", re.IGNORECASE)


def is_role_mention(text: str, start: int) -> bool:
    """ False for a lexicon word that names a kind of share, not a person: `parts de fondateur`. """
    return not _NOT_A_ROLE.search(text[max(0, start - 20):start])


# ---------------------------------------------------------------- location
# - A city is labelled by its name only; a bracket right after it (`Bruxelles (Est)`, `Saint-Gratien (Seine-et-Oise)`)
#   is not in the span, it is kept as the city's qualifier by the post-processing (city_qualifier).
# - country is a country name, never a nationality adjective (`belge`, `française`).
# - A city inside a court, company or street name is labelled too (`tribunal de commerce de [Bruxelles]`, `Banque de
#   [Bruxelles]`): every mention of a place is a city, nested in the longer entity.
# - A street address is the street and its number, without the city before it (`Gand, rue aux Draps` -> `rue aux
#   Draps`) and without trailing punctuation.
LOCATION_TYPES = {"country", "city", "street_address"}
BRACKET = re.compile(r"\s*\(([^()\n]{1,40})\)")
DISTRICT = re.compile(r"^(?:nord|sud|est|ouest|centre|[ivx]+|a\.\s*c\.|\d+(?:er|e|ème)?)$", re.IGNORECASE)
NATIONALITY = re.compile(r"^(?:belges?|fran[cç]aise?s?|allemande?s?|anglaise?s?|hollandaise?s?|néerlandaise?s?|"
                         r"luxembourgeoise?s?|italien(?:ne)?s?|espagnole?s?|suisses?|russes?|américaine?s?|"
                         r"autrichien(?:ne)?s?|congolaise?s?|belgisch(?:e)?|nederlandsch(?:e)?)$", re.IGNORECASE)
# words before a place name that make it a place (used when adding unlabelled city / country names)
PLACE_CUE = re.compile(r"(?:\bà|\bau|\ben|\blez|\blès|\bpar|\bte|\bin|\bvan|[,;(])\s*$", re.IGNORECASE)


def strip_bracket(text: str) -> str:
    """ A city span without a bracket at its end: `Bruxelles (Est)` -> `Bruxelles`. """
    match = re.search(r"\s*\([^()]*\)?\s*$", text)
    return text[:match.start()] if match and match.start() > 0 else text


def city_qualifier(text: str, end: int) -> dict | None:
    """ The bracket directly after a city in the text, as {text, kind}: kind `district` for a district or registration
        office (`Est`, `Sud`, `A. C.`), else `place` (`Seine-et-Oise`, `lez-Namur`). """
    match = BRACKET.match(text[end:end + 45])
    if not match:
        return None
    inner = match.group(1).strip()
    return {"text": inner, "kind": "district" if DISTRICT.match(inner) else "place"}


STREET_WORD = re.compile(r"(?:rue|avenue|boulevard|place|chaussée|quai|chemin|square|marché|impasse|digue|"
                         r"rempart|longue rue|courte rue|straat|steenweg|lei|plein|kaai|laan|street|road)\b",
                         re.IGNORECASE)


def standard_street(text: str | None) -> str | None:
    """ A street address in one form, `<street>, <number>`: without `n°` / `nº` / `no` / `numéro(s)` before the number
        and with a leading number moved to the end (`rue de Belleville, nº 251` -> `rue de Belleville, 251`;
        `127, avenue du Sud` -> `avenue du Sud, 127`; `rue aux Draps, numéros 30-32` -> `rue aux Draps, 30-32`). """
    if not text:
        return text
    s = re.sub(r"(?i)(?<![\w-])(?:n\s*[°ºo]\s*s?\.?|nos?\.|nr\.?|numéro\s*s?|num\.)\s*,?\s*(?=\d)", "", text)
    s = re.sub(r"\s+", " ", s).strip(" ,;.")
    lead = re.match(r"^(\d+[\w/-]*(?:\s*(?:[-–]|à)\s*\d+[\w/-]*)?)\s*,?\s+(.+)$", s)
    if lead and (STREET_WORD.match(lead.group(2)) or  # `79, Grosvenorstreet`, `12, Meir-straat`
                 re.search(r"(?i)(?:straat|street|strasse|straße|gasse|laan|weg|road|kaai|plein|court|lane|square)\b", lead.group(2))):
        s = f"{lead.group(2).strip(' ,')}, {lead.group(1)}"
    s = re.sub(r"\s*,\s*", ", ", s)
    return re.sub(r"(?<=\D),?\s+(?=\d+[\w/-]*$)", ", ", s) if re.search(r"\D\s+\d+[\w/-]*$", s) else s


def split_street(text: str | None) -> tuple[str | None, str | None]:
    """ (street, house number) of a street address: `rue de Belleville, nº 251` -> (`rue de Belleville`, `251`);
        `rue Descombes, n° 1 bis` -> (…, `1 bis`); `rue aux Draps, numéros 30-32` -> (…, `30-32`); no number -> None. """
    s = standard_street(text)
    if not s:
        return None, None
    m = re.match(r"^(.*\D),\s*(\d+[\w/]*(?:\s*(?:bis|ter|quater|[a-d])\b)?(?:\s*(?:[-–]|à)\s*\d+[\w/]*)?)$", s)
    return (m.group(1).strip(" ,"), m.group(2)) if m else (s, None)


def clean_street(text: str, cities: set[str]) -> tuple[int, int]:
    """ (start, end) offsets within a street address span without a city before it and trailing punctuation. """
    start, end = 0, len(text)
    match = re.match(r"([^,\d]{2,40}),\s+", text)
    if match and (match.group(1).strip() in cities or STREET_WORD.match(text[match.end():])):
        start = match.end()
    while end > start and text[end - 1] in " ,;.:\n":
        end -= 1
    return start, end


# ---------------------------------------------------------------- organisation
# - organization_name, corporate_body, legal_structure and office_type lose their determiner (`la société anonyme`,
#   `au siège social`, `l'assemblée générale`). business_activity is not used (too free a span to annotate the same way).
# - corporate_body is the full name with its qualifier: `assemblée générale extraordinaire`, `assemblée générale des
#   actionnaires`. Bare `assemblée` and `conseil d'administration` are labelled too.
# - legal_structure is a legal form (`société anonyme`), never a bare `société` (the company referred to) and never a
#   court.
# - A court is an organization_name (`tribunal de commerce de Liège`, without `greffe du`); a registration office is not
#   (`Bruxelles (Est)` is a city with its qualifier), nor is the `Moniteur belge` (a publication).
# - An organization_name in quotes loses them (`« Germania »` -> `Germania`).
# - Bare `siège` is an office_type only when a place follows (`La société a son siège à Arlon`), so every office_type
#   comes with the city it locates; the generic uses (`au siège de la société`, `fixer le siège`) are not labelled.
ORG_TYPES = {"organization_name", "corporate_body", "legal_structure", "office_type"}
DETERMINER_TYPES = ARTICLE_TYPES | ORG_TYPES
BODY_QUALIFIER = re.compile(r"^(?:\s+(?:générale?s?|ordinaires?|extraordinaires?|annuelles?|statutaires?|spéciales?|"
                            r"plénières?)|\s+des\s+(?:actionnaires|obligataires|associés|sociétaires|porteurs\s+de\s+"
                            r"(?:parts|titres|actions|obligations)|membres|commanditaires))+", re.IGNORECASE)
BODY_WORD = re.compile(r"(?<![\w-])(?:assemblées?(?:\s+générales?)?|conseil\s+d['’]administration|conseil\s+général|"
                       r"collège\s+des\s+commissaires|comité\s+de\s+direction|algemeene?\s+vergadering|"
                       r"raad\s+van\s+beheer)(?![\w-])", re.IGNORECASE)
BARE_SOCIETE = re.compile(r"^(?:soci[ée]t[ée]s?|vennootschappen?|maatschappij(?:en)?)$", re.IGNORECASE)
COURT = re.compile(r"tribunal|court\b|rechtbank|justice\s+de\s+paix|greffe", re.IGNORECASE)
NOT_AN_ORG = re.compile(r"^(?:[Mm]oniteur(?:\s+[Bb]elge)?|[Rr]ecueil\s+des\s+[Aa]ctes.*|[A-ZÀ-Ý][\w'’-]+\s*\([^()]*\)?)$")
OFFICE_WORD = re.compile(r"(?<![\w-])si[èe]ges?(?:\s+(?:social|sociaux|administratif|administratifs|d['’]exploitation|"
                         r"principal|commercial))?(?![\w-])", re.IGNORECASE)
PLACE_AFTER = re.compile(r"^\s*(?:est\s+|sera\s+|reste\s+)?(?:(?:établi|fixé|situé|transféré)e?s?\s+)?(?:à|au|en|dans)\s+"
                         r"(?:l['’]\s*)?[A-ZÀ-Ýa-z]", re.IGNORECASE)


def body_end(text: str, end: int) -> int:
    """ The end of a corporate_body span extended over its qualifiers (`assemblée générale` + ` extraordinaire`). """
    match = BODY_QUALIFIER.match(text[end:end + 80])
    return end + match.end() if match else end


def unquote(text: str) -> tuple[int, int]:
    """ (start, end) within text without the quotes around all of it (`« Germania »`). """
    match = re.match(r"^([«\"“„']\s*)(.*?)(\s*[»\"”'])$", text, re.DOTALL)
    return (match.end(1), match.end(2)) if match else (0, len(text))


def court_start(text: str) -> int:
    """ Offset within a court name after a leading `greffe du ` (the court itself is the organisation). """
    match = re.match(r"(?:le\s+|au\s+)?greffe\s+(?:du|de\s+la)\s+", text, re.IGNORECASE)
    return match.end() if match else 0


def seat_with_place(text: str, end: int) -> bool:
    """ Whether a bare `siège` ending at `end` is followed by the place it is in. """
    return bool(PLACE_AFTER.match(text[end:end + 40]))
COURT_NAME = re.compile(r"(?<![\w-])(?i:tribunal\s+(?:de\s+commerce|de\s+première\s+instance|civil)|justice\s+de\s+paix|"
                        r"cour\s+d['’]appel)(?:\s*,?\s+(?:de|d['’]|du)\s*(?:la\s+)?[A-ZÀ-Ý][\w'’-]*(?:[ -][A-ZÀ-Ý][\w'’-]*)*)?")
OFFICE_ABBREVIATION = re.compile(r"^\(?\s*(?:[A-Z]\.?\s*){1,4}(?:(?:et|&)\s+(?:[A-Z]\.?\s*){1,5})?\)?$")


def clean_org_name(full: str, start: int, end: int) -> tuple[int, int] | None:
    """ (start, end) of an organization_name after the conventions, None when it is not a name: a bare `société`,
        the Moniteur, a registration office or its abbreviation; outer quotes, `greffe du` and trailing punctuation
        removed; a court extended over its town (`tribunal de commerce` + ` de Bruxelles`). """
    text = full[start:end]
    if BARE_SOCIETE.match(text.strip()) or NOT_AN_ORG.match(text.strip()) or not_an_org_name(text) or (
            OFFICE_ABBREVIATION.match(text.strip()) and (in_office_bracket(full, start, end) or text.strip()[:1] == "(")):
        return None
    s, e = unquote(text)
    start, end = start + s, start + e
    if COURT.search(full[start:end]):
        start += court_start(full[start:end])
        court = COURT_NAME.match(full, start) or DUTCH_COURT.match(full, start)
        if court and court.end() > end:
            end = court.end()
    while end > start and full[end - 1] in " ,;:\n":
        end -= 1
    return (start, end) if end > start else None


def in_office_bracket(text: str, start: int, end: int) -> bool:
    """ Whether text[start:end] sits in a bracket after a place: `Bruxelles (A. J. P. et A. S. S. P.)`. """
    open_at = text.rfind("(", max(0, start - 40), start)
    return open_at >= 0 and ")" not in text[open_at:start] and ")" in text[end:end + 30]


# An organization_name is always the full, longest name: a legal form right before it belongs to it (`société anonyme
# La Réassurance internationale`), and of two overlapping names the longest is kept.
LEGAL_PREFIX = re.compile(r"(?i:(?:soci[ée]t[ée]|compagnie|naamlooze\s+vennootschap)(?:\s+(?:anonyme|coopérative|"
                          r"en\s+nom\s+collectif|en\s+commandite(?:\s+(?:simple|par\s+actions))?))?)\s*,?\s*$")


def legal_prefix_start(full: str, start: int) -> int:
    """ The start of an organization_name extended over a legal form directly before it, if the name starts with a
        capital or a quote (`société anonyme La Réassurance`, `société anonyme « Unican »`). """
    if not re.match(r"[A-ZÀ-Ý«\"“]", full[start:start + 1]):
        return start
    match = LEGAL_PREFIX.search(full[max(0, start - 60):start])
    return max(0, start - 60) + match.start() if match and match.group(0).strip() else start


def longest(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """ The spans not contained in a longer one of the list. """
    return [(s, e) for s, e in spans if not any(a <= s and e <= b and (a, b) != (s, e) for a, b in spans)]


# Newspapers and gazettes are publications, not organisations (like the Moniteur); firms built from persons are
# organisations (`Van Cutsem fils et Cie`); other institutions (universities, ministries, higher courts) are not
# labelled: only companies and courts (tribunal de commerce / de première instance / civil, justice de paix, rechtbank).
NEWSPAPER = re.compile(r"^(?:(?:le|la|l['’]|the)\s+)?(?:journal|gazette|petit\s+bleu|métropole|moniteur|recueil|bulletin|"
                       r"courrier|écho|indépendance|étoile\s+belge|soir|peuple|patriote|standaard|times|london\s+gazette)"
                       r"\b|\b(?:journal|gazette)\b", re.IGNORECASE)
FIRM = re.compile(r"(?:\s(?:et|&|en)\s+(?:Cie|C°|C\b|Co\b|compagnie)\.?|\set\s+fils|\sfils\s+et\s+Cie|\sfrères)\s*$|^Maisons?\s",
                  re.IGNORECASE)
INSTITUTION = re.compile(r"^(?:(?:la|le|l['’])\s*)?(?:université|ministère|cour\s+d['’]appel|cour\s+de\s+cassation|"
                         r"cour\s+des\s+comptes|conseil\s+d['’]état|chambre\s+des\s+représentants|sénat|parlement|"
                         r"administration\s+des)\b", re.IGNORECASE)
DUTCH_COURT = re.compile(r"(?<![\w-])(?i:(?:rechtbank\s+van\s+(?:eersten\s+aanleg|koophandel)|handelsrechtbank|"
                         r"vredegerecht)(?:\s*,?\s*dd\.\s*handelsrechtbank)?)"
                         r"(?:\s+(?:te|van)\s+[A-ZÀ-Ý][\w'’-]*(?:[ -][A-ZÀ-Ý][\w'’-]*)*)?")


LEGAL_FORM_ONLY = re.compile(r"^(?i:soci[ée]t[ée]s?\s+(?:anonymes?|coopératives?|en\s+nom\s+collectif|en\s+commandite"
                             r"(?:\s+(?:simple|par\s+actions))?|civiles?)|naamlooze\s+vennootschap)$")


def org_relabel(label: str, text: str) -> str:
    """ The right type of an organization_name that is a body (`assemblée`) or only a legal form (`société anonyme`). """
    t = re.sub(r"(?i)^(?:la|le|les|l['’])\s*", "", text.strip())
    if label == "organization_name" and BODY_WORD.fullmatch(t):
        return "corporate_body"
    if label == "organization_name" and LEGAL_FORM_ONLY.match(t):
        return "legal_structure"
    return label


def is_firm(text: str) -> bool:
    return bool(FIRM.search(text.strip()))


def not_an_org_name(text: str) -> bool:
    """ A newspaper, an institution other than a court, or a bare `société` (after any article). """
    t = text.strip()
    return bool(NEWSPAPER.search(t) or INSTITUTION.match(t)
                or BARE_SOCIETE.match(re.sub(r"(?i)^(?:la|le|les|l['’]|cette|la\s+dite|ladite|la\s+présente)\s*", "", t)))


# ---------------------------------------------------------------- legal / document
# - legal_act is a noun (group) naming a deed, document or procedure (`procès-verbal`, `statuts`, `procuration`,
#   `dissolution`, `liquidation`, `modification aux statuts`), without determiner and framing words (`en liquidation`,
#   `Extrait du procès-verbal`). Verbs and participles (`Enregistré`, `Déposé`, `approuve`, `nommés`), generic words
#   (`la loi`, `votes`, `registres`, `convocations`, `bilan`) and formulas (`bon pour pouvoir`) are not.
# - archive_reference is the whole stamp reference (`volume 208, folio 67, case 3`, `Recueil spécial 1903, numéro
#   2259`).
# - deed_number is the number with its marker (`numéro 5922`, `n° 546`), never inside an archive_reference.
LEGAL_TYPES = {"legal_act", "deed_number", "archive_reference"}
LEGAL_FRAME = re.compile(r"^(?:(?:en|par|de|du|des|la|le|les|un|une|au|aux)\b\s*|[dl]['’]\s*|(?:extrait|copie|"
                         r"expédition|projet|texte)\s+(?:d[ue]s?\b|de\s+la\b|de\s+l['’])\s*)+", re.IGNORECASE)
LEGAL_STOP = re.compile(r"^(?:lois?|votes?|registres?|convocations?|bilans?|bon|comptes?|signatures?|présente?s?|"
                        r"présent|ci-dessus|ci-après|ce|cet|cette|ces|dit|dite|même|susdit|articles?|art\.?|pour|"
                        r"tous|toutes?|voie|droits?|ordre|pertes?|actions?|the|a\.|sous|société|mandataires?|"
                        r"recueil|paragraphes?|pièces?|dispositions?)$", re.IGNORECASE)
VERB_FORM = re.compile(r"^[\w'’-]*(?:é|ée|és|ées|ait|aient|era|eront)$|^(?:approuve|approuvent|décide|"
                       r"nomme|autorise|ratifie|accepte|déclare|constate|vote|confère|donne|réélit|élit|fixe|modifie|"
                       r"dissout|dissoute|prononce|appelle|désigne|réélus?|élus?|représenter|donner|constituer|dresser|"
                       r"signer|souscrire|fonder|nedergelegd|neergelegd|opgemaakt|geregistreerd)$", re.IGNORECASE)
NOUN_IN_E = {"arrêté", "traité", "comité", "société", "décret", "contrat", "jugement", "testament", "avenant",
             "règlement", "agrément", "abonnement", "arrangement", "engagement", "consentement", "acte", "rapport"}
ARCHIVE_REF = re.compile(r"(?i:vol(?:ume)?\.?\s*\d+\s*,?\s*f(?:olio|ol|o)?\.?\s*\d+(?:\s*(?:r°|v°|recto|verso))?"
                         r"(?:\s*,?\s*(?:case|c\.)\s*\d+)?|recueil\s+spécial\s+(?:de\s+)?\d{4}\s*,?\s*"
                         r"n(?:uméro|°|o)\.?\s*\d+)")
DEED_MARKER = re.compile(r"(?i:(?:numéro|n°|no\.?|nr\.?)\s*)$")


def legal_act_span(full: str, start: int, end: int) -> tuple[int, int] | None:
    """ (start, end) of a legal_act after the conventions, None when it is a verb, a generic word or a formula. """
    text = full[start:end]
    match = LEGAL_FRAME.match(text)
    if match and text[match.end():].strip():
        start += match.end()
    while end > start and full[end - 1] in " ,;:.\n":
        end -= 1
    words = full[start:end].split()
    if not words:
        return None
    head = words[0].lower().strip("'’")
    if LEGAL_STOP.match(head) or (VERB_FORM.match(head) and head not in NOUN_IN_E):
        return None
    return start, end


def archive_span(full: str, start: int, end: int) -> tuple[int, int]:
    """ The full stamp reference overlapping a span (`olume 85, folio 91` -> `volume 85, folio 91, case 11`). """
    for match in ARCHIVE_REF.finditer(full, max(0, start - 30), min(len(full), end + 40)):
        if match.start() < end and start < match.end():
            return match.span()
    return start, end


def deed_span(full: str, start: int, end: int) -> tuple[int, int]:
    """ A deed number with its marker before it (`5922` -> `numéro 5922`), without trailing punctuation. """
    marker = DEED_MARKER.search(full[max(0, start - 12):start])
    if marker:
        start = max(0, start - 12) + marker.start()
    while end > start and full[end - 1] in " ,;:.\n":
        end -= 1
    return start, end


# ---------------------------------------------------------------- date
# - date: without leading article / preposition and trailing punctuation, keeping `courant`, `dernier`, `prochain`;
#   date lists and quarters (`3e TRIM. 1909`) are dates; relative dates (`ce jour`, `aujourd'hui`) are not labelled.
# - time_period: a duration only (`cinq ans`, `trente ans`, `durée illimitée`), never a clock time (`onze heures du
#   matin`) or a frequency (`chaque année`).
NUMBER_WORD = (r"(?:un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|quatorze|quinze|seize|vingt|"
               r"vingts|trente|quarante|cinquante|soixante|septante|octante|nonante|cent|cents|mille|million|millions|"
               r"et|quatre-vingts?)")
NUMBER = rf"(?:\d[\d.,  ]*\d|\d|(?!et\b){NUMBER_WORD}(?:[\s-]+{NUMBER_WORD})*)"
DATE_FRAME = re.compile(r"^(?:(?:le|la|du|au|en|ce|dès\s+le|à\s+partir\s+du|jusqu['’]au|depuis\s+le|à\s+dater\s+du)\b\s*)+",
                        re.IGNORECASE)
RELATIVE_DATE = re.compile(r"^(?:ce\s+jour(?:-là)?|aujourd['’]hui|(?:le\s+)?même\s+jour|lendemain|veille|dito|idem|"
                           r"ce\s+(?:mois|matin|soir))$", re.IGNORECASE)
MONTH = re.compile(r"\b(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre|january|"
                   r"february|march|april|may|june|july|august|september|october|november|december|januari|februari|"
                   r"maart|juni|juli|augustus)\b|\b1[6-9]\d\d\b", re.IGNORECASE)
CLOCK_TIME = re.compile(r"\b(?:heures?|h\.|midi|minuit|uur)\b", re.IGNORECASE)
FREQUENCY = re.compile(r"^(?:chaque|tous\s+les|toutes\s+les|par\s+an\b|annuellement|jaarlijks|elk)", re.IGNORECASE)
DURATION = re.compile(rf"(?<![\w-]){NUMBER}\s+(?:ans|années|année|mois|jours|semaines|jaar|jaren|maanden|dagen)\b|"
                      r"(?i:durée\s+illimitée|terme\s+illimité)", re.IGNORECASE)


def date_span(full: str, start: int, end: int) -> tuple[int, int] | None:
    """ (start, end) of a date after the conventions, None for a relative date. """
    if RELATIVE_DATE.match(full[start:end].strip(" ,;:\n")):
        return None
    match = DATE_FRAME.match(full[start:end])
    if match and full[start + match.end():end].strip():
        start += match.end()
    while end > start and full[end - 1] in " ,;:\n":
        end -= 1
    return None if RELATIVE_DATE.match(full[start:end].strip()) else (start, end)


def period_kind(text: str) -> str | None:
    """ time_period for a duration, date for a date in disguise, None for a clock time or a frequency. """
    t = text.strip()
    if CLOCK_TIME.search(t) or FREQUENCY.match(t):
        return None
    if MONTH.search(t) and not DURATION.search(t):
        return "date"
    return "time_period"


# ---------------------------------------------------------------- securities
# - number_of_shares: the number with its security noun (`deux actions`, `10 parts sociales`), never a percentage.
# - number_of_votes: every `N voix` / `N stemmen`.
# - share_class: any kind of security, bare or specific (`actions`, `obligations`, `parts sociales`, `actions
#   privilégiées`, `actions de capital`), also nested inside a number_of_shares; a bare `parts` only after a number.
# - share_nominal_value: the value per share; capital_nominal_value: the share capital and its changes; amount: every
#   other sum of money (fees, instalments, prices, thresholds, accounts).
# - capital_category: a kind of capital or reserve (`capital social`, `capital libéré`, `fonds de réserve`), never a
#   legal form (-> legal_structure) nor `actions de capital` (-> share_class).
SECURITY_TYPES = {"number_of_shares", "number_of_votes", "share_class", "share_nominal_value", "capital_category",
                  "capital_nominal_value", "amount"}
_QUALIFIER = (r"(?:\s+(?:privilégiées?|ordinaires?|de\s+capital|de\s+jouissance|de\s+dividende|au\s+porteur|nominatives?|"
              r"de\s+fondateur|sociales?|bénéficiaires?|d['’]intérêts?|entièrement\s+libérées?|libérées?|souscrites?|"
              r"nouvelles?|anciennes?))*")
SECURITY = re.compile(r"(?<![\w-])(?i:actions?|obligations?|coupures?|aandeel(?:en)?|aandelen|parts?(?=\s+(?:sociales?|de\s+"
                      r"fondateur|bénéficiaires?|d['’]intérêts?|de\s+dividende)))" + f"(?i:{_QUALIFIER})(?![\\w-])")
_AFTER_NUMBER = re.compile(rf"(?:\b{NUMBER_WORD}|\d)\s+$", re.IGNORECASE)


def bare_parts(full: str):
    """ (start, end) of every bare `parts` right after a number (`dix parts`): a security; elsewhere (`pour leur
        part`) it is not. """
    for match in re.finditer(r"(?<![\w-])parts?(?![\w-])", full, re.IGNORECASE):
        before = full[max(0, match.start() - 25):match.start()]
        if _AFTER_NUMBER.search(before) and not re.search(r"(?:d['’]|pour\s+|de\s+)une\s+$", before, re.IGNORECASE):
            yield match.span()
PERCENT = re.compile(r"pour\s*cent|%|p\.\s*c\.|procent", re.IGNORECASE)
VOTES = re.compile(rf"(?<![\w-]){NUMBER}\s+(?:voix|stemmen|stem)\b", re.IGNORECASE)
MONEY = re.compile(rf"(?<![\w-]){NUMBER}\s*(?:francs?|franken|frank|fr\.|frs\.?|fr(?=\s)|centimes?|centiemen)(?:\s*{NUMBER}\s*"
                   r"(?:c\.|centimes?|centiemen|c(?=\s)))?", re.IGNORECASE)
CAPITAL_KIND = re.compile(r"(?<![\w-])(?i:capital\s+(?:social|libéré|souscrit|autorisé|initial|nominal|versé)|"
                          r"fonds\s+(?:de\s+réserve|social|de\s+prévision)|réserve\s+(?:légale|statutaire|extraordinaire)|"
                          r"avoir\s+social|capital)(?![\w-])")  # bare `capital` = the share capital (capital social)
NOT_CAPITAL_KIND = re.compile(r"(?i:en\s+commandite|en\s+nom\s+collectif|commandite\s+simple|anonyme)")


def money_kind(full: str, start: int, end: int) -> str:
    """ share_nominal_value (a value per share), capital_nominal_value (the share capital) or amount, from the words
        around a sum of money. """
    before, after = full[max(0, start - 70):start].lower(), full[end:end + 30].lower()
    if re.search(r"(?:actions?|obligations?|parts?|coupures?|titres?)\s+(?:de|d['’])\s*$", before) or \
            re.match(r"\s*(?:par|chacune|l['’]une|chaque|per)\b", after):
        return "share_nominal_value"
    sentence = re.split(r"[.;]\s", before)[-1]
    if re.search(r"capital|kapitaal", sentence) and not re.search(r"reçu|ontvangen|versement|libér", sentence[-30:]):
        return "capital_nominal_value"
    return "amount"


def is_security_mention(full: str, start: int, end: int) -> bool:
    """ False for `actions` meaning lawsuits (`tous procès, actions`, `actions en justice`). """
    return not (re.search(r"(?:procès|instances?|poursuites|droits)\W{0,4}(?:et\s+)?$", full[max(0, start - 20):start],
                          re.IGNORECASE)
                or re.match(r"\s*(?:en\s+justice|judiciaires?|et\s+procès|civiles|personnelles)", full[end:end + 20],
                            re.IGNORECASE))


def shares_end(full: str, end: int) -> int:
    """ The end of a number_of_shares extended over the security noun right after it (`deux` + ` actions`). """
    match = SECURITY.match(full, end + len(full[end:]) - len(full[end:].lstrip()))
    if match and not full[end:match.start()].strip():
        return match.end()
    match = re.match(r"\s+parts?(?![\w-])", full[end:end + 8])
    return end + match.end() if match else end


# The securities domain is learned with 4 tags (what a span visibly is); the finer types are derived by rule:
#   quantity  -> number_of_votes (`voix`, `stemmen`) or number_of_shares (any other noun)
#   amount    -> money_kind attribute (share_nominal_value / capital_nominal_value / amount) where the context says so
#   security  -> a kind of security that is not part of a quantity; capital_category unchanged
TO_FOUR = {"number_of_shares": "quantity", "number_of_votes": "quantity", "share_class": "security",
           "share_nominal_value": "amount", "capital_nominal_value": "amount", "amount": "amount",
           "quantity": "quantity", "security": "security", "capital_category": "capital_category"}
FOUR_TAGS = {"quantity", "security", "amount", "capital_category"}


def quantity_kind(text: str) -> str:
    """ number_of_votes or number_of_shares, from the noun of a quantity. """
    return "number_of_votes" if re.search(r"\b(?:voix|stemmen|stem)\b", text, re.IGNORECASE) else "number_of_shares"


def derive_securities(entities: list[dict], full: str) -> list[dict]:
    """ The finer securities types for output: a quantity gets `derived` number_of_shares / number_of_votes, an amount
        its `money_kind` (share_nominal_value / capital_nominal_value / amount). """
    out = []
    for e in entities:
        if e["label"] == "quantity":
            e = {**e, "derived": quantity_kind(e["text"])}
        elif e["label"] == "amount":
            e = {**e, "money_kind": money_kind(full, e["start"], e["end"])}
        elif e["label"] == "capital_category" and e["text"].strip().lower() == "capital":
            e = {**e, "normalized": "capital social"}  # a bare `capital` is the share capital
        out.append(e)
    return out


def amount_span(full: str, start: int, end: int) -> tuple[int, int]:
    """ An amount: the sum with the period of an abbreviation (`2 fr. 40 c.`), without `par action` / `chacune` after
        it, with a leading `un` (`un million de francs`). """
    text = full[start:end]
    cut = re.search(r"\s+(?:par\s+(?:action|part|titre|obligation)|chacune?|l['’]une?)\b.*$", text, re.IGNORECASE)
    if cut:
        end = start + cut.start()
    while end > start and full[end - 1] in " ,;:\n":
        end -= 1
    if re.search(r"\b(?:c|fr|frs)$", full[start:end], re.IGNORECASE) and full[end:end + 1] == ".":
        end += 1
    lead = re.search(r"(?:\b(?:un|une)\s+)$", full[max(0, start - 6):start], re.IGNORECASE)
    if lead and re.match(r"(?:million|milliard)", full[start:end], re.IGNORECASE):
        start = max(0, start - 6) + lead.start()
    return start, end


def quantity_span(full: str, start: int, end: int) -> tuple[int, int]:
    """ A quantity with its whole noun: `huit cents actions` + ` ordinaires`, a bare number + its noun. """
    end = shares_end(full, end)
    for match in SECURITY.finditer(full, start, min(len(full), end + 60)):
        if match.start() < end <= match.end():
            end = match.end()
    while end > start and full[end - 1] in " ,;:.\n":
        end -= 1
    return start, end


def capital_mention(full: str, start: int) -> bool:
    """ False for the `capital` of a security name (`actions de capital`, `parts de capital`). """
    return not re.search(r"(?:actions?|parts?|titres?|obligations?|coupures?)\s+(?:de|du)\s+$",
                         full[max(0, start - 20):start], re.IGNORECASE)


# --- currencies (structuring): one table, every written form -> a normalised name ---------------------------------
CURRENCIES = [("francs", r"francs?(?:[\s-]or)?|franken|frank|frs?\.|frs|fr(?=[\s,;)]|$)"),
              ("florins", r"florins?|fl\.|gulden"),
              ("marks", r"marks?|mk\.|reichsmarks?"),
              ("livres sterling", r"livres?(?:\s+sterling)?|l\.\s*st\.?|£|pounds?"),
              ("dollars", r"dollars?|\$"),
              ("lires", r"lires?|lire"),
              ("pesetas", r"pesetas?"),
              ("roubles", r"roubles?"),
              ("couronnes", r"couronnes?|kronen"),
              ("piastres", r"piastres?"),
              ("pesos", r"pesos?"),
              ("milreis", r"milreis|reis"),
              ("yen", r"yens?"),
              ("taels", r"taels?")]
CURRENCY = "|".join(f"(?:{p})" for _, p in CURRENCIES)
_NUMBER = r"\d[\d.,  ]*\d|\d"
AMOUNT = (rf"(?:(?:£|\$)\s*(?:{_NUMBER})|(?:{_NUMBER})\s*(?:{CURRENCY})(?:\s*\d+\s*(?:c\.|centimes?|cents?)(?=[\s,;.)]|$))?)")


def to_number(written: str) -> int | float | str:
    """ A number as written in the deeds (`6,500`, `1.250.000`, `1 250 000`, `2,50`): a separator followed by exactly
        three digits groups thousands, else it marks the decimals; the text unchanged when it is no number. """
    digits = re.sub(r"[\s  ]", "", written)
    if not re.fullmatch(r"\d[\d.,]*", digits):
        return written
    decimals = re.search(r"[.,](\d{1,2})$", digits)
    whole = digits[:decimals.start()] if decimals else digits
    if not re.fullmatch(r"\d{1,3}(?:([.,])\d{3}(?:\1\d{3})*)?|\d+", whole):
        return written  # mixed or irregular grouping: keep as written
    n = int(re.sub(r"\D", "", whole))
    return n + int(decimals.group(1).ljust(2, "0")) / 100 if decimals else n


def amount_in_words(text: str) -> dict:
    """ {amount, currency} of a sum written in words (`sept cent mille francs` -> 700000 francs, `un million` ->
        1000000): the longest run of number words before the currency; the text as the amount when none. """
    from src.processors.text_processor.structure.acts import number  # the French number reader of the dates

    cur = re.search(rf"(?i)(?:\s+de)?\s+({CURRENCY})(?=[\s,;.)]|$)", text)
    words = re.findall(r"[a-zà-ÿ]+(?:-[a-zà-ÿ]+)*", text[:cur.start()] if cur else text, re.IGNORECASE)
    for k in range(len(words)):
        n = number(" ".join(words[k:]))
        if n is not None:
            out = {"amount": n}
            if cur:
                out["currency"] = next((name for name, p in CURRENCIES if re.fullmatch(rf"(?i)(?:{p})", cur.group(1))),
                                       cur.group(1))
            return out
    return {"amount": text}


def split_amount(text: str | None) -> dict | None:
    """ {amount, currency} of a sum as written: `6,500 francs` -> amount 6500, currency `francs`; `£ 20,000` -> 20000
        livres sterling; `2 fr. 40 c.` -> 2.4 francs. The amount is a number (to_number), else the text. """
    if not text:
        return None
    m = re.search(rf"(?i)(?:(?P<sym>£|\$)\s*(?P<n1>{_NUMBER})|(?P<n2>{_NUMBER})\s*(?P<cur>{CURRENCY}))"
                  r"(?:\s*(?P<cents>\d{1,2})\s*(?:c\.|centimes?|cents?)(?=[\s,;.)]|$))?", text)
    if not m:
        number = re.search(_NUMBER, text)
        return {"amount": to_number(number.group(0).strip())} if number else amount_in_words(text)
    written = m.group("sym") or m.group("cur")
    name = next((n for n, p in CURRENCIES if re.fullmatch(rf"(?i)(?:{p})", written.strip())), written)
    amount = to_number((m.group("n1") or m.group("n2")).strip())
    if m.group("cents") and isinstance(amount, int):
        amount += int(m.group("cents")) / 100
    return {"amount": amount, "currency": name}


# the words of an occupation up to its complement (`négociants | en vins`, `marchands | de bois`; Dutch `kooplieden
# | in granen`, where `en` joins two occupations)
_COMPLEMENT = re.compile(r"(?i)\s(?:(?:de|du|des|en|au|aux|à|pour|chez|sur|van|in|te|bij)(?:\s|$)|d['’])")
_COMPLEMENT_NL = re.compile(r"(?i)\s(?:van|in|te|bij|voor|der|des|op)(?:\s|$)")
# plural endings that are no plural: `commis`, `bourgeois`, `fils`, `gros`
_NOT_PLURAL = re.compile(r"(?i)(?:is|us|ss|os|ois|ais|ès|ex)$|^sans$")
# Dutch plurals in -en; not French singulars (`pharmacien`, `doyen`, `européen`) nor Dutch ones (`schepen`, `deken`)
_DUTCH_IRREGULAR = {"lieden": "man", "lui": "man", "smeden": "smid", "schepenen": "schepen", "bedienden": "bediende",
                    "beambten": "beambte", "getuigen": "getuige", "boden": "bode", "weduwen": "weduwe",
                    "leden": "lid", "kinderen": "kind"}
_NOT_DUTCH_PLURAL = re.compile(r"(?i)(?:ien|yen|éen|ïen|^schepen|^deken|^examen|^gewezen|^verscheiden)$")


def _dutch_plural(word: str) -> bool:
    w = word.lower()
    return len(w) > 5 and (w.endswith("en") or any(w.endswith(k) for k in _DUTCH_IRREGULAR)) \
        and not _NOT_DUTCH_PLURAL.search(w) and not re.search(r"[éèêàâçô]", w)


def _singular_dutch(word: str) -> str:
    """ `fabriekanten` -> `fabriekant`, `notarissen` -> `notaris`, `advocaten` -> `advocaat`, `kooplieden` ->
        `koopman`, `gemachtigden` -> `gemachtigde`. """
    for plural, singular in _DUTCH_IRREGULAR.items():
        if word.lower().endswith(plural):
            return word[:len(word) - len(plural)] + singular
    stem = word[:-2]
    if re.search(r"(?i)(?:igd|ld|nd|lijk|isch)$", stem) and not re.search(r"(?i)(?:aand|oond|eend)$", stem):
        return stem + "e"  # `gemachtigden`, `afgevaardigden`, `geestelijken`
    if re.search(r"(?i)([bdfgklmnprst])\1$", stem):
        return stem[:-1]  # `notarissen`, `bakkers` (s-plural elsewhere)
    m = re.search(r"(?i)(?<![aeiou])([aou])([bdfgklmnprst])$", stem)
    if m and re.search(r"(?i)[aeiou].*[aeiou]|^[^aeiou]*[aeiou][^aeiou]", stem[:m.start()] + m.group(1)):
        return stem[:m.start()] + m.group(1) * 2 + m.group(2)  # open syllable: `advocaten`, `leeraren`
    return stem


def _singular_word(word: str) -> str:
    if _dutch_plural(word):
        return _singular_dutch(word)
    if len(word) <= 3 or _NOT_PLURAL.search(word) or not re.search(r"(?i)[sx]$", word):
        return word
    if re.search(r"(?i)eaux$", word):  # `chapeaux`
        return word[:-1]
    if re.search(r"(?i)aux$", word):  # `généraux`, `communaux`
        return word[:-3] + ("al" if word[-3:].islower() else "AL")
    return word[:-1]


def singular_occupations(text: str) -> list[str]:
    """ One person's occupations from a shared plural one (`tous deux négociants` -> `négociant`, `fabriekanten` ->
        `fabriekant`): each word before the complement in the singular, the complement as written (`marchands de
        bois` -> `marchand de bois`); two occupations joined by `et` / `en` are two (`négociants et armateurs` ->
        `négociant`, `armateur`). A singular occupation stays as written (`commissionnaire et expéditeur`, `commis`). """
    words = text.split()
    # the head after `ancien(s)` / `ex-` / `gewezen` / `oud-`: `gewezen notarissen` -> `gewezen notaris`
    head = next((w for w in words if not re.fullmatch(r"(?i)gewezen|oud-?|ex-?", w)), "")
    dutch = any(_dutch_plural(w.split("-")[-1]) for w in words if not re.fullmatch(r"(?i)gewezen|oud-?|ex-?", w))
    if not head or not dutch and (_NOT_PLURAL.search(head) or not re.search(r"(?i)[a-zà-ÿ][sx]$", head) or len(head) <= 3):
        return [text]
    cut = (_COMPLEMENT_NL if dutch else _COMPLEMENT).search(text)
    lead, rest = (text[:cut.start()], text[cut.start():]) if cut else (text, "")
    joiner = r"\s+(?:en|et)\s+" if dutch else r"\s+et\s+"
    parts = re.split(joiner, lead) if not rest or not re.search(joiner, rest) else [lead]
    out = []
    for k, part in enumerate(parts):
        singular = " ".join("-".join(_singular_word(x) for x in w.split("-")) for w in part.split())
        out.append(singular + (rest if k == len(parts) - 1 else ""))
    return out


# `et Cie` as the OCR misreads it: `C $ ^{16} $`, `C. 16`, `C ne`, `Cle`, `C^{ie}`, `C 10` (a superscript `ie`)
CIE_OCR = re.compile(r"(?<=\bet\s)C(?:\s*\$?\s*\^\s*\{\s*(?:ie|1[06])\s*\}\s*\$?|\.?\s*1[06]\b|\s+ne\b|le\b|ie\b|°|o\b)\.?")


def firm_suffix(name: str) -> str:
    """ `G. Paumier du Verger et C. 16` -> `G. Paumier du Verger et Cie`. """
    return CIE_OCR.sub("Cie", name)


# One given name in its French, Dutch, German, English, Latin and Italian forms: a signer who signs `CARL. SIEGER`
# is the `Charles Sieger` of the deed body. Used only to match mentions with the same surname in one deed. Accents
# and case folded; no diminutives or pet names (`Jef`, `Lise`), which are not the same name in all regions.
_GIVEN_NAME_GROUPS = """
charles carl karl karel carolus carlo | frederic fritz friedrich frederik frederick fredericus federico |
guillaume wilhelm willem william guilielmus guglielmo | jean johann johannes jan john joannes giovanni juan |
jacques jakob jacob jacobus james giacomo | pierre peter pieter petrus pietro pedro |
henri heinrich hendrik henry henricus enrico | louis ludwig lodewijk ludovicus luigi |
francois franz frans franciscus francesco francis | joseph josef jozef josephus giuseppe |
georges georg george joris georgius | antoine anton antoon antonius antonio anthony |
auguste august augustus augusto | edouard eduard edward eduardo | alexandre alexander alessandro |
nicolas nikolaus nicolaas nicolaus nicola | michel michael michiel michele | andre andreas andries andrew andrea |
adolphe adolf adolph adolfo | gustave gustav gustaaf | ernest ernst | emile emil emilio | theodore theodor theodorus |
philippe philipp philip filip philippus filippo | mathieu matthias matthijs mattheus matteo |
etienne stephan stefan stephanus stefano | corneille cornelis cornelius | adrien adriaan adrianus adriano |
laurent lorenz laurens laurentius lorenzo | hubert hubertus | rodolphe rudolf rudolph rodolfo |
conrad konrad coenraad | maurice moritz maurits mauritius | oscar oskar | leopold leopoldus |
marie maria | jeanne johanna joanna giovanna | catherine katharina catharina caterina |
guillaumine wilhelmina willemina | josephine josefine josephina | francoise franziska francisca
"""
GIVEN_NAME_FORM = {name: i for i, group in enumerate(_GIVEN_NAME_GROUPS.split("|")) for name in group.split()}


def same_given_name(a: str, b: str) -> bool:
    """ `Carl` / `Charles`, `Fritz` / `Frédéric`: the same given name in another language (folded, lower case). """
    i, j = GIVEN_NAME_FORM.get(a), GIVEN_NAME_FORM.get(b)
    return i is not None and i == j
