""" What a deed does, apart from what it mentions: the main act and the secondary acts, the deed's own date and place
    (its closing formula), form (notarial or private), registration and deposit, and the earlier acts it cites.

    Only the deed section counts (see linker.sections: not the annexed procurations), and a sentence of the statutes
    that is conditional (`En cas de dissolution …`, `la société peut être prorogée …`) is not an act of the deed. With
    a Moniteur header (`4673. — Name, legal form, à City. — Dissolution.`) the header's act is the main act.
"""

import re

MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12}
MONTH = r"(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[ûu]t|septembre|octobre|novembre|d[ée]cembre)"
UNITS = {"zéro": 0, "un": 1, "une": 1, "premier": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
         "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
         "quinze": 15, "seize": 16, "vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50,
         "soixante": 60}
NUMBER_WORDS = r"(?:[a-zéèû]+(?:[\s-]+(?:et[\s-]+)?[a-zéèû]+)*)"

# main act types by priority, with their operative phrases (present tense, not a clause of the statutes)
ACTS = [
    ("constitution", r"il\s+est\s+formé|est\s+formée\s+(?:par\s+les\s+présentes|entre)|forment\s+(?:entre\s+eux\s+)?une\s+"
                     r"société|constituent\s+(?:entre\s+eux\s+)?une\s+société|(?:déclarent|ont\s+déclaré)\s+(?:constituer|"
                     r"former)|ont\s+arrêté\s+(?:ainsi\s+qu['’]il\s+suit\s+)?les\s+statuts"),
    ("dissolution", r"est\s+dissoute|(?:prononcent|prononce|décident|décide|décidé)\s+(?:la\s+)?dissolution|"
                    r"déclarent\s+dissoudre"),
    ("merger", r"(?:décide|décident|approuve|approuvent)\s+(?:la\s+)?fusion|absorbe\b"),
    ("modification of statutes", r"(?:apporte|apportent|décide\s+d['’]apporter)\s+(?:aux\s+statuts|les\s+modifications)|"
                                 r"(?:sont|est)\s+modifiée?s?\s+comme\s+suit|modifi(?:e|ent)\s+(?:comme\s+suit\s+)?"
                                 r"l['’]article"),
    ("capital increase", r"(?:augmente|porte|décide\s+d['’]augmenter)\s+le\s+capital|capital\s+(?:social\s+)?est\s+"
                         r"(?:augmenté|porté)"),
    ("capital reduction", r"(?:réduit|décide\s+de\s+réduire)\s+le\s+capital|capital\s+(?:social\s+)?est\s+réduit"),
    ("prorogation", r"(?:proroge|prorogent|décide\s+de\s+proroger)\s+(?:la\s+durée|la\s+société)|durée\s+de\s+la\s+"
                    r"société\s+est\s+prorogée"),
    ("closure of liquidation", r"clôtur\w+\s+(?:de\s+)?la\s+liquidation|liquidation\s+est\s+(?:close|clôturée)"),
    # an actual resignation, not the statutes' rule (`La démission d'un sociétaire est constatée …`)
    ("resignation", r"(?-i:[A-ZÀ-Ý][\wà-ÿ'’-]+),\s+[^.;]{0,80}?\bdémissionnaires?\b|(?:accepte\w*|prend\s+acte\s+de)\s+(?:la\s+|les\s+)?démissions?|(?:donne|donné|"
                    r"offre|offert|présente|présenté)e?s?\s+(?:sa|leur)\s+démission"),
    # someone is named (a title or a `:` list), not the statutes' rule (`Les directeurs sont nommés par le conseil`)
    ("appointment", r"(?:sont|est|ont\s+été|a\s+été)\s+nommée?s?\b[^.:;]{0,60}(?:administrat|commissaire|directeur|"
                    r"gérant|liquidat)\w*[^.;]{0,40}(?::|\b(?:MM?|Mme)\.?\s+[A-ZÀ-Ý])|(?:nomme|réélit|renomme)\s+"
                    r"(?:en\s+qualité\s+de\s+)?(?:administrat|commissaire)\w*[^.;]{0,40}\b(?:MM?|Mme)\.?\s+[A-ZÀ-Ý]|"
                    r"\b(?:MM?|Mme)\.?\s+[A-ZÀ-Ý][^.;]{0,80}\b(?:est|sont)\s+nommée?s?\s+(?:administrat|commissaire)"),
]
SECONDARY = [("apport", r"font\s+apport|fait\s+apport|apportent\s+à\s+la\s+société"),
             ("liquidator appointment", r"chargée?s?\s+de\s+(?:la\s+)?liquidation|nommée?s?\s+liquidat")]
CONDITIONAL = re.compile(r"(?i)\ben\s+cas\s+de\b|\bpourr?a\b|\bpourront\b|\bpeut\b|\bpeuvent\b|\bsera\b|\bseront\b|"
                         r"\bserait\b|\bdevra\b|\bdevront\b|\bs['’]il\b|\blorsque\b")
HEADER_ACTS = [("constitution", r"constitution"), ("dissolution", r"dissolution"), ("merger", r"fusion"),
               ("modification of statutes", r"modification"), ("capital increase", r"augmentation\s+de\s+capital"),
               ("capital reduction", r"réduction\s+de\s+capital"), ("prorogation", r"prorogation"),
               ("closure of liquidation", r"clôture"), ("resignation", r"démission"),
               ("appointment", r"nomination"), ("transformation", r"transformation"), ("liquidation", r"liquidation")]
CLOSING_FORMULA = re.compile(r"(?i)dont\s+acte|fait\s+et\s+passé|ainsi\s+fait|fait\s+(?:en\s+(?:double|triple|"
                             r"\w+\s+exemplaires?|autant\s+d['’]originaux[^,]*)\s*,?\s*)?à\s+[A-ZÀ-Ý]")
PLACE = re.compile(r"\bà\s+([A-ZÀ-Ý][\wà-ÿ'’-]+(?:[\s-][A-ZÀ-Ý][\wà-ÿ'’-]+)*)")
REGISTERED = re.compile(r"(?i)\benregistré\b")
REFERENCE = re.compile(r"(?i)vol(?:ume)?\.?\s*\d+[^.]*?(?:case|c\.)\s*\d+|vol(?:ume)?\.?\s*\d+,\s*fol(?:io)?\.?\s*\d+\w*")
REG_PLACE = re.compile(r"\bà\s+([A-ZÀ-Ý][\wà-ÿ'’-]+(?:[\s-][A-ZÀ-Ý][\wà-ÿ'’-]+)*(?:\s*\([A-ZÀ-Ý][^)]{1,30}\))?)")
AMOUNT_FR = r"\d[\d.,]*\s*(?:francs?|fr\.(?:\s*\d+\s*c\.)?)"
# `Reçu 2 fr. 40 c.`, `aux droits de 6 fr. 60 c.`, `Reçu pour société 7 francs, et à titre de marché 147 francs`
FEE = re.compile(rf"(?i)(?:reçu|récu|aux\s+droits\s+de)\b,?\s*([^.]{{0,60}}?{AMOUNT_FR}(?:[^.]{{0,60}}?{AMOUNT_FR})?)")
RECEVEUR = re.compile(r"(?i)(?:le\s+receveur,?\s*\(?\s*sign[ée]\s*\)?,?\s*|\bpar\s+(?:M\.|Mr\.?|monsieur)\s*)"
                      r"(?-i:((?:[A-ZÀ-Ý]\.\s*)*[A-ZÀ-Ý][\wà-ÿ'’-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’-]+){0,2}))")
DEPOSIT = re.compile(r"(?i)déposée?\s+au\s+greffe\s+du\s+(tribunal[^,()]*?\b(?:de|d['’])\s*(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)")
CITED = re.compile(r"(?i)\b(constituée?|modifiée?|prorogée?|dissoute|transformée?|passée?|reçue?)\b,?\s+(?:par\s+)?acte\b")


def number(words: str) -> int | None:
    """ A French number in words or digits (`vingt-quatre`, `mil huit cent quatre-vingt`, `dix-neuf cent neuf`). """
    words = words.strip().lower()
    if re.fullmatch(r"\d+", words):
        return int(words)
    total, current, seen = 0, 0, False
    for w in (x.strip(".,;:") for x in re.split(r"[\s-]+", words)):
        if w in ("et", "le", "l'an", ""):
            continue
        if w in ("mil", "mille"):
            total += (current or 1) * 1000
            current, seen = 0, True
        elif w in ("cent", "cents"):
            current, seen = (current or 1) * 100, True
        elif w in ("vingt", "vingts") and current % 100 == 4:
            current, seen = current - 4 + 80, True  # quatre-vingt
        elif w in UNITS:
            current, seen = current + UNITS[w], True
        else:
            return None
    return total + current if seen else None


DATE = re.compile(rf"(?i)(?:\b(\d{{1,2}})(?:er|e)?|\b({NUMBER_WORDS}?))\s+(?:du\s+mois\s+de\s+|de\s+)?({MONTH})\b"
                  rf"(?:\s*,?\s*(\d{{4}}|{NUMBER_WORDS}))?")


def leading_number(words: str) -> tuple[int | None, int]:
    """ (value, characters used) of the longest run of number words at the start (`mil huit cent quatre-vingt, en
        présence` -> 1880). """
    spans = [m.span() for m in re.finditer(r"\S+", words)]
    for k in range(len(spans), 0, -1):
        n = number(words[spans[0][0]:spans[k - 1][1]].strip(" ,"))
        if n is not None:
            return n, spans[k - 1][1]
    return None, 0


def trailing_number(words: str) -> int | None:
    """ The longest run of number words at the end (`ce vingt-un` -> 21, `le 24` -> 24). """
    parts = re.split(r"\s+", words.strip(" ,"))
    for k in range(len(parts)):
        n = number(" ".join(parts[k:]))
        if n is not None:
            return n
    return None


def parse_date(window: str) -> tuple[str | None, str | None]:
    """ (ISO date, matched text) of the first date in the window: `24 février 1880`, `le 24 du mois de février` with
        `l'an 1880` before it, `le vingt février mil huit cent quatre-vingt`, `l'an mil huit cent quatre-vingt, le
        vingt-trois février`. """
    for m in DATE.finditer(window):
        # the day is what follows the last `le` / `ce` (`l'an mil huit cent quatre-vingt le vingt et un février`)
        day = int(m.group(1)) if m.group(1) else trailing_number(re.split(r"(?i)\b(?:le|ce)\b", m.group(2) or "")[-1])
        year, used = leading_number(m.group(4)) if m.group(4) else (None, 0)
        start, end = m.start(), (m.start(4) + used if year else m.end(3))
        if not year or year < 1000:  # the year before: `l'an 1880, le 24 du mois de février`
            an = list(re.finditer(rf"(?i)l['’]an\s+(\d{{4}}|{NUMBER_WORDS}?)\s*(?:,|(?=\ble\b|\bce\b))", window[:m.end(3)]))
            if an:
                year, start, end = number(an[-1].group(1)), an[-1].start(), m.end(3)
        month = MONTHS.get(m.group(3).lower())
        if day and 1 <= day <= 31 and year and 1700 <= year <= 2100:
            return f"{year:04d}-{month:02d}-{day:02d}", window[start:end].strip(" ,.")
    return None, None


def sentences(text: str, start: int, end: int):
    """ (start, end) of the sentences of text[start:end] (at `.`, `;`, `:` or a blank line). """
    pos = start
    for m in re.finditer(r"[.;:](?=\s)|\n\n", text[start:end]):
        yield pos, start + m.end()
        pos = start + m.end()
    if pos < end:
        yield pos, end


def operative(text: str, spans: list[tuple[int, int]], patterns) -> list[tuple[str, int, int]]:
    """ [(act, sentence start, sentence end)] of the patterns found in non-conditional sentences of the spans, in
        priority order. """
    found = []
    for act, pattern in patterns:
        for start, end in spans:
            hit = None
            for a, b in sentences(text, start, end):
                m = re.search(rf"(?i){pattern}", text[a:b])
                if m and not CONDITIONAL.search(text[a:b]):
                    hit = (a, b)
                    break
            if hit is not None:
                found.append((act, *hit))
                break
    return found


def registration(window: str) -> dict:
    """ {text, place (with its bracket qualifier, `Bruxelles (Centre)`), date, reference (volume, folio, recto/verso,
        case), fee, receveur} of a registration formula (`Enregistré à …, le …, volume …, case …, Reçu 2 fr. 40 c. Le
        receveur, (signé) X` / `… aux droits de 6 fr. 60 c., par M. Gombert`). """
    iso, _ = parse_date(window)
    place, ref = REG_PLACE.search(window), REFERENCE.search(window)
    fee, receveur = FEE.search(window), RECEVEUR.search(window)
    return {"text": window.strip(), "place": place.group(1) if place else None, "date": iso,
            "reference": ref.group(0) if ref else None, "fee": fee.group(1).strip() if fee else None,
            "receveur": receveur.group(1).strip(" ,.") if receveur else None}


LEGALISATION = re.compile(r"(?i)vu\s+par\s+nous,?\s*([^,]{3,90}?),?\s+pour\s+(?:valoir\s+)?légalisation")
# `suivant procuration passée devant le notaire Grosemans, …, le 24 février dernier`: the deed refers to an annex
PROCURATION_REF = re.compile(r"(?i)(?:suivant|en\s+vertu\s+d[e'’]\s*(?:la\s+)?|par)\s+(?:la\s+)?procurations?\b[^;\n]{0,220}")
APPEARED = re.compile(r"(?i)\b(?:a|ont)\s+comparu\s*[:：]?")
MANDATARY = re.compile(r"(?i)(?:constitu\w*\s+(?:pour\s+)?(?:son|sa|leur)?\s*mandataire\b|donne\w*\s+(?:par\s+les\s+"
                       r"présentes\s+)?(?:procuration|pouvoir)\s+à\b)[^.;]{0,40}?(?=\b(?:MM?|Mme)\.?\s|\b(?-i:[A-ZÀ-Ý]))")


def actor_id(persons: list[dict], name: str | None):
    """ The actor whose name variants end with the same surname word (`G. Nyssens` -> Nyssens). """
    if not name:
        return None
    last = name.lower().split()[-1].strip(".,")
    return next((p["id"] for p in persons if any(v.lower().split()[-1].strip(".,") == last
                                                 for v in p.get("name_variants", []) if v.split())), None)


def mention_after(persons: list[dict], offset: int, limit: int = 200):
    """ The actor with the first mention within `limit` characters after offset. """
    best = None
    for p in persons:
        for m in p.get("mentions", []):
            if offset <= m["start"] < offset + limit and (best is None or m["start"] < best[0]):
                best = (m["start"], p["id"])
    return best[1] if best else None


def closing_date(text: str, a: int, b: int):
    """ ({text, iso} date, place, span) from the closing formula of text[a:b] (`Dont acte, fait et passé à X, …`). """
    for m in CLOSING_FORMULA.finditer(text, a, b):
        window = text[m.start():m.start() + 600]
        iso, date_text = parse_date(window)
        if iso:
            cut = window.find(date_text)
            place = PLACE.search(window[:cut] if cut > 0 else window[:120])
            return {"text": date_text, "iso": iso}, (place.group(1) if place else None), \
                (m.start(), m.start() + (cut + len(date_text) if cut >= 0 else 120))
    return None, None, None


def registration_after(text: str, start: int, end: int):
    """ (registration, span) of the first `Enregistré …` in text[start:end], with the receveur's line after it. """
    m = REGISTERED.search(text, start, end)
    if not m:
        return None, None
    parts = text[m.start():m.start() + 400].split("\n\n")
    window = parts[0] + (" " + parts[1] if len(parts) > 1 and re.match(r"(?i)\s*le\s+receveur", parts[1]) else "")
    length = len(parts[0]) + (2 + len(parts[1]) if window != parts[0] else 0)
    return registration(window), (m.start(), m.start() + length)


def legalisation(text: str, start: int, end: int):
    """ ({function, of, place, date, by}, span) of `Vu par nous, <function>, pour légalisation de la signature de Me X
        … <place>, le <date>. (Signé) Y`. """
    m = LEGALISATION.search(text, start, end)
    if not m:
        return None, None
    window = text[m.start():min(end, m.start() + 400)].split("\n\n")[0]
    iso, _ = parse_date(window)
    of = re.search(r"(?i)signature\s+de\s+(?:M\s*e|Me|M\.)?\s*([A-ZÀ-Ý][\wà-ÿ'’-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’-]+)*)", window)
    by = re.search(r"(?i)\(sign[ée]\)\s*((?-i:[A-ZÀ-Ý])[\wà-ÿ'’.-]+(?:\s+(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)*)", window)
    place = re.search(r"\.\s*([A-ZÀ-Ý][\wà-ÿ'’-]+),\s+le\s", window)
    return {"function": m.group(1).strip(), "of": of.group(1) if of else None, "place": place.group(1) if place else None,
            "date": iso, "by": by.group(1).strip(" ,.") if by else None}, (m.start(), m.start() + len(window))


def notary_of(persons: list[dict], text: str, a: int, expedition: bool = True):
    """ The notary of a section: a notary named in its opening formula, else (the deed) after `Pour expédition`. """
    for p in persons:
        if "notary" not in p.get("roles", []):
            continue
        for m in p.get("mentions", []):
            if a <= m["start"] < a + 200 or expedition and re.search(r"(?i)pour\s+expédition\s*:?\s*$",
                                                                     text[max(0, m["start"] - 25):m["start"]]):
                return p["id"]
    return None


def annex_record(text: str, sec: dict, persons: list[dict]) -> tuple[dict, list[tuple[int, int]]]:
    """ A procuration (or other annex) before another notary: who gives power to whom, when, where, registered and
        legalised how. """
    a, b = sec["start"], sec["end"]
    date, place, span = closing_date(text, a, b)
    reg, reg_span = registration_after(text, span[0] if span else a, b)
    leg, leg_span = legalisation(text, a, b)
    appeared, mand = APPEARED.search(text, a, b), MANDATARY.search(text, a, b)
    in_section = lambda p: any(a <= m["start"] < b for m in p.get("mentions", []))
    record = {"type": "procuration" if sec["label"].startswith("annex: procuration") else "annex",
              "label": sec["label"], "start": a, "end": b, "notary": notary_of(persons, text, a, expedition=False),
              "date": date, "place": place,
              "grantor": mention_after(persons, appeared.end()) if appeared else None,
              "mandatary": mention_after(persons, mand.end(), 60) if mand else None,
              "witnesses": [p["id"] for p in persons if "witness" in p.get("roles", []) and in_section(p)],
              "registration": reg, "legalisation": leg}
    if reg and reg.get("receveur"):
        reg["receveur_id"] = actor_id(persons, reg["receveur"])
    if leg and leg.get("by"):
        leg["by_id"] = actor_id(persons, leg["by"])
    spans = [x for x in (span, reg_span, leg_span) if x] + \
        ([(appeared.start(), appeared.end())] if appeared else []) + ([(mand.start(), mand.end())] if mand else [])
    return record, spans


def header_act(header: str | None) -> str | None:
    """ The act a Moniteur header names (`347. — Dissolution de Société.` -> dissolution), None for a company name. """
    return next((act for act, pattern in HEADER_ACTS if re.search(rf"(?i){pattern}", header or "")), None)


def deed_record(text: str, secs: list[dict], header: str | None, act_number: str | None, persons: list[dict],
                company: dict) -> dict:
    """ The deed's own record (see the module docstring); `notary` is the id of the notary's person record;
        `consumed`: the text spans the record was read from (their NER entities are not leftovers). """
    deed_spans = [(s["start"], s["end"]) for s in secs if s["label"] == "deed"]
    a, b = deed_spans[0] if deed_spans else (0, len(text))
    record = {"act_number": act_number, "header": header, "act_type": None, "secondary_acts": [], "form": None,
              "date": None, "place": None, "notary": None, "registration": None, "deposit": None, "cited_acts": [],
              "annexes": []}
    consumed: list[tuple[int, int]] = []

    found = operative(text, [(a, b)], ACTS)
    if header:
        record["act_type"] = header_act(header)
    if record["act_type"] is None and found:
        record["act_type"] = found[0][0]
    more = operative(text, [(a, b)], SECONDARY)
    record["secondary_acts"] = list(dict.fromkeys(act for act, *_ in found + more if act != record["act_type"]))
    consumed += [(x, y) for _, x, y in found + more]

    deed_text = text[a:b]
    private = bool(re.search(r"(?i)entre\s+les\s+soussignés|sous\s+seing\s+privé\s*,?\s*(?:fait|entre)|fait\s+en\s+"
                             r"(?:double|triple|\w+\s+exemplaires)", deed_text)) and \
        not re.match(r"(?i)\s*(?:par-?\s?devant|pardevant|devant)\b", deed_text)
    record["form"] = "private" if private else "notarial"

    record["date"], record["place"], span = closing_date(text, a, b)
    record["inventory_span"] = (span[1], b) if span else None  # after the closing formula: signatures, inventories
    if span:
        consumed.append(span)
    consumed += [m.span() for m in PROCURATION_REF.finditer(text, a, b)]
    if record["date"] is None and header:  # fallback: the header's date
        iso, date_text = parse_date(header)
        if iso:
            record["date"] = {"text": date_text, "iso": iso}

    record["registration"], span = registration_after(text, span[0] if span else b, b)
    if span:
        consumed.append(span)
        if record["registration"].get("receveur"):
            record["registration"]["receveur_id"] = actor_id(persons, record["registration"]["receveur"])

    dep = DEPOSIT.search(text)
    if dep:
        window = text[dep.start():dep.start() + 250].split(")")[0]
        iso, _ = parse_date(window)
        record["deposit"] = {"text": window.strip(" ("), "court": dep.group(1), "date": iso}
        consumed.append((dep.start(), dep.start() + len(window)))

    record["notary"] = notary_of(persons, text, a)

    last_notary = None
    for m in CITED.finditer(text, a, b):
        window = text[m.start():m.start() + 220]
        stop = re.search(r"\bet\s+(?:constituée?|modifiée?|prorogée?|dissoute|transformée?)\b|;|\n\n", window[5:])
        window = window[:5 + stop.start()] if stop else window
        iso, date_text = parse_date(window)
        if not iso or (record["date"] and iso == record["date"]["iso"]):
            continue
        n = re.search(r"(?:M\s*e|Me|Mc|notaire)\s+([A-ZÀ-Ý][\wà-ÿ'’-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’-]+)*)", window)
        notary_name = n.group(1) if n else (last_notary if re.search(r"(?i)même\s+notaire", window) else None)
        last_notary = notary_name or last_notary
        verb = m.group(1).lower()
        act = ("constitution" if verb.startswith("constitu") else "modification" if verb.startswith("modifi") else
               "prorogation" if verb.startswith("prorog") else "dissolution" if verb.startswith("dissout") else
               "transformation" if verb.startswith("transform") else "act")
        reg = re.search(r"(?i)\benregistrée?\b", window)
        reg_window = text[m.start() + reg.start():m.start() + reg.start() + 250].split(";")[0].split("\n\n")[0] \
            if reg else ""
        cited = {"act": act, "date": iso, "date_text": date_text, "notary": notary_name,
                 "private": bool(re.search(r"(?i)sous\s+seing\s+privé", window)),
                 "registration": registration(reg_window) if reg else None, "text": window.strip()}
        if cited["registration"] and cited["registration"].get("receveur"):
            cited["registration"]["receveur_id"] = actor_id(persons, cited["registration"]["receveur"])
        record["cited_acts"].append(cited)
        consumed.append((m.start(), m.start() + max(len(window), reg.start() + len(reg_window) if reg else 0)))

    for sec in secs:
        if sec["label"].startswith("annex"):
            annex, spans = annex_record(text, sec, persons)
            record["annexes"].append(annex)
            consumed += spans
    statutes = re.search(r"(?i)\bart(?:icle)?\.?\s*1(?:er)?\b[.\s]", text[a:b])
    closing = CLOSING_FORMULA.search(text, a + statutes.end(), b) if statutes else None
    record["statutes_span"] = (a + statutes.start(), closing.start() if closing else b) if statutes else None
    if header:  # the header's entities are the title (`347. — Dissolution de Société.`)
        consumed.append((0, len(header)))
    record["consumed"] = sorted(consumed)
    return record
