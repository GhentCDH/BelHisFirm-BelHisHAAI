""" Statute clauses of the deed's own company, read by their fixed formulas (no NER):

    object         `La société a pour objet …`, `ayant pour objet (spécial) …`, `a pour but …`: the whole clause, up
                   to the next article / title heading (in an extract without articles: to the end of the paragraph)
    term           duration (`Sa durée est de trente années`, `pour un terme de neuf années`), start (`commencera le
                   1er février 1880`, `prend cours aujourd'hui`, `à partir du jour de sa constitution` -> the deed date)
                   and end (`finira le 1er juillet 1888`, `finissant à la même époque l'an 1889`); an end not written
                   is computed from start + duration in years (marked `computed`)
    seat           `Le siège de la société est fixé à Ethe, au domicile de M. Thomas Fery-Capon`: city, street address,
                   the person at whose home it is; transfers (`Le siège social de Louvain est transporté de chez M.
                   Robert Peters chez M. Prosper Keulemans`)
    contributions  cash (`La mise de fonds de chaque associé est de 6,500 francs`, `6,000 francs par chacun des MM.
                   Devillez et 4,000 francs par chacun des autres associés`, `M. X apporte 5,000 francs`) and in kind
                   (`Les comparants font apport de …`, to the actors with the role contributor)

    The subject of a clause must be the company: `les assemblées … auraient pour objet`, `L'année sociale commence`,
    `la durée des fonctions d'administrateur`, `prêts consentis pour une durée de` and the seat of a comparant
    (`ayant son siège à`) are not read. Each function returns its values and the spans it read (the passages of the
    evidence file; their entities are not leftovers).
"""

import re
from datetime import date

from src.processors.text_processor.structure.acts import AMOUNT_FR, number, parse_date, sentences
from src.utils.gliner_utils.conventions import STREET_WORD, city_qualifier

HEADING = re.compile(r"(?:\b(?:Art(?:icle)?\.?|ART\.?)\s*\d+\s*(?:er|e|bis|ter)?\s*[.:—–-]|\bTITRE\s+[IVX\d]|\bCHAPITRE\s+[IVX\d])")
COMPANY = r"(?:la\s+(?:présente\s+)?société|cette\s+société|elle)"
OBJECT = re.compile(rf"(?i)\b(?:{COMPANY}\s+(?:a|aura)\s+pour\s+(?:objet|but)|ayant\s+pour\s+(?:objet|but)|"
                    rf"l['’]objet\s+de\s+la\s+société\s+(?:est|sera|consiste\s+(?:dans|en)))\s*(?:spécial|principal)?\s*[:,]?\s*")
CITY = r"[A-ZÀ-Ý][\wà-ÿ'’]+(?:[-\s](?:sur|sous|lez|lès|en|le|la|les|de|du|aux?|Saint|Sainte)?-?[A-ZÀ-Ý][\wà-ÿ'’]+)*"
OBJECT_STOP = re.compile(r"(?<=[.;])\s+(?=Le\s+siège|La\s+durée|Sa\s+durée|La\s+(?:raison|firme|signature)\s+social|"
                         r"Le\s+capital|Le\s+fonds\s+social|La\s+société\s+(?:est\s+constituée|commence|prend|prendra|a\s+pris|"
                         r"aura\s+une\s+durée|a\s+son\s+siège)|Elle\s+(?:aura|a\s+son|commence|prend)|Les\s+commissaires|"
                         r"Le\s+conseil|Les\s+administrateurs|L['’]assemblée)|"
                         r",\s*(?:elle\s+)?(?:a\s+établi|aura\s+(?:une\s+durée|son\s+siège)|a\s+son\s+siège|est\s+et\s+demeure|"
                         r"est\s+dissoute|sera\s+dissoute)\b|"
                         r"\s*[(\[]\s*\d+\s*l(?:ig|ignes?|ng)\.?\s*[)\]]")  # `(125 lig.)`: the end of the notice
NOT_COMPANY = re.compile(r"(?i)année\s+sociale|exercice|bilan|assemblée|fonctions|mandat|prêts?|bail|location|concession")

YEARS = r"(?P<n>\d+|[a-zà-ÿ-]+(?:\s+(?:et\s+)?[a-zà-ÿ-]+){0,3}?)\s+(?P<unit>ans|années|année|mois)\b(?P<half>\s+et\s+demi)?"
DURATION = re.compile(rf"(?i)(?:\bdurée\s+(?:de\s+la\s+société\s+)?(?:est|sera)\s+(?:fixée\s+)?(?:à|de)\s+|"
                      rf"\baura\s+une\s+durée\s+de\s+|\bpour\s+(?:un\s+terme|une\s+durée|un\s+temps)\s+de\s+|"
                      rf"\b(?:constituée|contractée|formée)\s+pour\s+(?!un\s+terme|une\s+durée|un\s+temps)){YEARS}")
START = re.compile(r"(?i)\b(?:commencera|commence|a\s+commencé|prendra\s+cours|prend\s+cours|a\s+pris\s+cours|prenant\s+cours|"
                   r"ont\s+pris\s+cours|prendront\s+cours|courra|courront|à\s+partir\s+du|à\s+dater\s+du)\b\s*")
END = re.compile(r"(?i)\b(?:finira|finissant|finissent|pour\s+finir|expirera|expirant|prendra\s+fin|se\s+terminera|"
                 r"jusqu['’]au)\b\s*")
DISSOLVED = re.compile(r"(?i)dissou|liquidation|mise\s+en\s+liquidation")  # `est dissoute à partir du …`: no term
TODAY = re.compile(r"(?i)^(?:à\s+(?:dater|partir)\s+)?(?:d['’]|de\s+)?(?:aujourd['’]\s*hui|ce\s+jour|la\s+date\s+(?:de\s+ce\s+jour|des\s+"
                   r"présentes|du\s+présent\s+acte)|(?:du\s+|le\s+)?jour\s+de\s+(?:sa|la)\s+constitution|(?:la\s+)?date\s+"
                   r"de\s+(?:sa|la)\s+constitution|(?:ce|le)\s+jour\s+même)")
SAME_TIME = re.compile(r"(?i)^(?:à\s+)?la\s+même\s+(?:époque|date)\s+(?:de\s+)?l['’]an(?:née)?\s+(\d{4})")

SEAT = re.compile(rf"(?i)siège\s+(?:social\s+|de\s+la\s+société\s+)?(?:est|sera)\s+(?:fixé|établi|situé)?\s*(?:à|au|en)\s+(?=[A-ZÀ-Ý])|"
                  rf"{COMPANY}\s+(?:a|aura)\s+son\s+siège\s+(?:social\s+)?(?:à|au|en)\s+(?=[A-ZÀ-Ý])|"
                  rf"dont\s+le\s+siège\s+(?:social\s+)?(?:est|sera)\s+(?:fixé|établi)?\s*à\s+(?=[A-ZÀ-Ý])|"
                  rf"a\s+établi\s+son\s+siège\s+(?:social\s+)?à\s+(?=[A-ZÀ-Ý])")
OWN_SEAT_ONLY = re.compile(r"(?i)siège\s+(?:social|de\s+la\s+société)")  # outside the statutes: no `dont le siège`
AT_PERSON = re.compile(r"(?i)\b(?:au\s+domicile\s+de|chez|en\s+la\s+demeure\s+de|dans\s+la\s+maison\s+de)\s+")
HONORIFIC = re.compile(r"(?:MM?\.|Mme|Mlle|Mr\.?|Monsieur|Madame|monsieur|madame|Me)\s*")
TRANSFER = re.compile(rf"(?i)siège\s+(?:social\s+)?(?:de\s+(?P<seat>{CITY})\s+)?(?:est|sera|a\s+été)\s+"
                      r"(?:transporté|transféré)e?\s*")

AMOUNT = rf"(?P<amount>{AMOUNT_FR})"
EACH = [re.compile(rf"(?i)(?:mise\s+(?:de\s+fonds|sociale)|apport|part\s+sociale|part\s+dans\s+le\s+capital)\s+de\s+chaque\s+"
                   rf"associé\s+(?:est|sera)\s+(?:fixée?\s+)?(?:de|à)\s+(?:la\s+somme\s+de\s+)?{AMOUNT}"),
        re.compile(rf"(?i)chacun\s+des\s+associés\s+(?:apporte|apportera|verse|versera|fournit|fournira|a\s+versé)\s+"
                   rf"(?:dans\s+la\s+société|à\s+la\s+société)?\s*(?:une\s+somme\s+de\s+|la\s+somme\s+de\s+)?{AMOUNT}"),
        re.compile(rf"(?i)(?:apportent|versent|verseront|fournissent)\s+chacun\s+(?:une\s+somme\s+de\s+|la\s+somme\s+de\s+)?{AMOUNT}")]
BY_EACH_OF = re.compile(rf"(?i){AMOUNT}\s+(?:par|pour)\s+chacun\s+des\s+(?:MM\.?|messieurs|sieurs)\s*(?P<surname>(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)")
BY_OTHERS = re.compile(rf"(?i){AMOUNT}\s+(?:par|pour)\s+chacun\s+des\s+autres\s+associés")
BY_ONE = re.compile(rf"(?i){AMOUNT}\s+(?:par|pour)\s+(?:M\.|Mme|Mlle|monsieur|madame)\s*")
BRINGS = re.compile(rf"(?i)\b(?:apporte|apportera|verse|versera|fournit|fournira)\s+(?:dans\s+la\s+société|à\s+la\s+société)?\s*"
                    rf"(?:une\s+somme\s+de\s+|la\s+somme\s+de\s+)?{AMOUNT}")
CAPITAL_CONTEXT = re.compile(r"(?i)capital|fonds|apport|mise|fourni|versé|souscri")
IN_KIND = re.compile(r"(?i)\b(?:font|fait)\s+apport\s+(?:à\s+la\s+société\s+)?|\bapportent\s+à\s+la\s+société\s+")
LIST_ITEM = re.compile(r"(?:^|\n|\s{2})\s*(?:\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?)|[A-Z]\.|[a-z]\))\s*")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" ,;:")


def sentence_around(text: str, pos: int, a: int, b: int) -> tuple[int, int]:
    for x, y in sentences(text, a, b):
        if x <= pos < y:
            return x, y
    return a, b


def clause_end(text: str, pos: int, b: int, limit: int = 250) -> int:
    """ The end of the clause from pos: the next `.` or `;` that is not after an initial or an abbreviation (a page
        break inside the sentence is no end: `à partir du jour de\\n\\nsa constitution`). """
    for m in re.finditer(r"[.;](?=\s|$)", text[pos:min(b, pos + limit)]):
        if not re.search(r"(?:\b[A-ZÀ-Ý]|\b(?:MM?|Mme|Mlle|Me|Cie|C|n|no|art|Art|fr|c|vol|St|Ste))$", text[pos:pos + m.start()]):
            return pos + m.end()
    return min(b, pos + limit)


def regions(text: str, statutes: tuple[int, int] | None, deed: tuple[int, int]) -> list[tuple[int, int]]:
    """ The statutes first (the company's own clauses), then the rest of the deed section. """
    return [statutes, deed] if statutes else [deed]


def ayant_subject(before: str) -> bool:
    """ `une société en nom collectif sous la firme L. Van Hoofstadt & C°, …, ayant pour objet`: the last noun phrase
        before `ayant` is the company (not `toutes opérations … ayant pour objet l'un des objets de la société`). """
    m = list(re.finditer(r"(?i)\b(?:société|association)\b", before))
    if not m:
        return False
    segment = before[m[-1].end():]
    if re.search(r"(?<!\b[A-ZÀ-Ý])(?<!\bC°)[.;:](?=\s)", segment):  # a sentence end in between (not an initial)
        return False
    return not re.search(r"(?i)\b(?:opérations|affaires|actes|entreprises|contrats|conventions|assemblées)\b", segment)


def object_clause(text: str, spans: list[tuple[int, int]]) -> tuple[str | None, tuple[int, int] | None]:
    for a, b in spans:
        for m in OBJECT.finditer(text, a, b):
            x, _ = sentence_around(text, m.start(), a, b)
            if NOT_COMPANY.search(text[x:m.start()]):
                continue  # `les assemblées … auraient pour objet`
            if re.match(r"(?i)ayant", m.group(0)) and not ayant_subject(text[max(a, m.start() - 200):m.start()]):
                continue  # `toutes opérations ayant pour objet l'un des objets de la société`
            nxt = HEADING.search(text, m.end(), b)
            end = min(nxt.start() if nxt else b, m.end() + 3000)
            if not HEADING.search(text, max(a, m.start() - 3000), m.start()) and not (nxt and nxt.start() - m.end() < 3000):
                para = re.search(r"\.\s*\n", text[m.end():end])  # an extract without articles: the paragraph
                end = m.end() + para.start() + 1 if para else end
            clause = text[m.end():end]
            if OBJECT_STOP.match(". " + clause.lstrip(), 1):
                continue  # `Elle a pour objet:  Les commissaires …` (the object text lost in the OCR order)
            stop = OBJECT_STOP.search(clause)  # the next clause (seat, duration, …) in the same article
            clause = clause[:stop.start()] if stop else clause
            clause = re.sub(r"\n\s*[A-ZÀ-Ý][\wà-ÿ' ]{2,40}\s*$", "", clause.rstrip())  # a side heading (`Commissaires`)
            clause = clean(clause)
            if len(clause) >= 5:
                return clause.rstrip("."), (m.start(), m.end() + len(text[m.end():m.end() + len(clause)]))
    return None, None


def iso_date(window: str, deed_iso: str | None) -> tuple[dict | None, int]:
    """ ({text, iso}, characters used) of a date at the start of window, or the deed date for `aujourd'hui`. """
    lead = re.match(r"(?:le|du|au)\s+", window)
    skip = lead.end() if lead else 0
    window = window[skip:]
    m = TODAY.match(window)
    if m:
        return {"text": clean(m.group(0)), "iso": deed_iso, "relative": "deed date"}, skip + m.end()
    iso, written = parse_date(window[:60])
    if iso and window.find(written) <= 12:
        at = window.find(written)
        written = re.sub(r"(?i)^(?:à\s+)?(?:partir|dater)\s+d[ue]\s+", "", clean(written))
        return {"text": written, "iso": iso}, skip + at + len(window[at:at + 60].split(written.split()[-1], 1)[0]) + len(written.split()[-1])
    return None, 0


def add_years(iso: str, n: int) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    try:
        return date(y + n, m, d).isoformat()
    except ValueError:  # 29 February
        return date(y + n, m, 28).isoformat()


def term(text: str, spans: list[tuple[int, int]], deed_iso: str | None) -> tuple[dict, list[tuple[int, int]]]:
    out, used = {}, []
    for a, b in spans:
        for m in DURATION.finditer(text, a, b):
            x, _ = sentence_around(text, m.start(), a, b)
            y = clause_end(text, m.start(), b)
            before = text[x:m.start()]
            if NOT_COMPANY.search(before) or (re.match(r"(?i)\bpour\s", m.group(0)) and not re.search(
                    r"(?i)société|constituée|contractée|formée|association", before)):
                continue  # `prêts consentis pour une durée de`
            n = number(m.group("n"))
            if n is None:
                continue
            out["duration"] = clean(f"{m.group('n')} {m.group('unit')}{m.group('half') or ''}")
            out["_years"] = n if m.group("unit").lower().startswith("an") and not m.group("half") else None
            used.append((m.start(), m.end()))
            rest = text[m.end():y]  # `trente ans à partir du jour de sa constitution`, `qui ont pris cours le …`
            s = START.search(rest)
            if s and "start" not in out:
                when, k = iso_date(text[m.end() + s.end():y] if not re.search(r"(?i)à\s+(?:partir|dater)", s.group(0))
                                   else text[m.end() + s.start():y], deed_iso)
                if when:
                    out["start"] = when
            break
        if "duration" in out:
            break
    for a, b in spans:
        for pattern, key in ((START, "start"), (END, "end")):
            if key in out:
                continue
            for m in pattern.finditer(text, a, b):
                x, _ = sentence_around(text, m.start(), a, b)
                y = clause_end(text, m.start(), b)
                before = text[x:m.start()]
                if NOT_COMPANY.search(before) or DISSOLVED.search(before) or \
                        not re.search(r"(?i)société|\belle\b|\bans\b|années|terme|durée", before):
                    continue
                window = text[m.end():y] if not re.match(r"(?i)à\s+(?:partir|dater)", m.group(0)) else text[m.start():y]
                if key == "end":
                    same = SAME_TIME.match(re.sub(r"^(?:le|au)\s+", "", window))
                    if same and (out.get("start") or {}).get("iso"):
                        out["end"] = {"text": clean(same.group(0)),
                                      "iso": f"{same.group(1)}{out['start']['iso'][4:]}"}
                        used.append((m.start(), m.end() + same.end()))
                        break
                when, k = iso_date(window, deed_iso)
                if when:
                    out[key] = when
                    used.append((m.start(), m.end() + k))
                    break
    years = out.pop("_years", None)
    if "end" not in out and years and (out.get("start") or {}).get("iso"):
        out["end"] = {"iso": add_years(out["start"]["iso"], years), "computed": True}
    return out, used


def person_at(text: str, pos: int, persons: list[dict], limit: int = 25):
    """ {id} of the actor whose mention starts right after pos (after an honorific), else {name} as written. """
    h = HONORIFIC.match(text, pos)
    start = h.end() if h else pos
    for p in persons:
        for m in p.get("mentions", []):
            if pos <= m["start"] <= start + 3:
                return {"id": p["id"]}
    name = re.match(r"(?:[A-ZÀ-Ý][\wà-ÿ'’.-]*\s*){1,4}", text[start:start + limit + 40])
    return {"name": clean(name.group(0))} if name else None


def seat_clause(text: str, statutes: tuple[int, int] | None, deed: tuple[int, int],
                persons: list[dict]) -> tuple[dict, list[tuple[int, int]]]:
    seat, used = {}, []
    for a, b in regions(text, statutes, deed):
        for m in SEAT.finditer(text, a, b):
            if (a, b) != statutes and not OWN_SEAT_ONLY.search(m.group(0)):
                continue
            x, _ = sentence_around(text, m.start(), a, b)
            y = clause_end(text, m.start(), b)
            if NOT_COMPANY.search(text[x:m.start()]) or re.search(r"(?i)ayant\s+son", text[max(x, m.start() - 15):m.start()]):
                continue
            city = re.match(CITY, text[m.end():y])
            if not city:
                continue
            end = m.end() + city.end()
            seat["city"] = city.group(0)
            q = city_qualifier(text, end)
            if q:
                seat["qualifier"] = q["text"]
            rest = text[end:y]
            addr = re.search(rf"^\s*(?:\([^)]*\))?\s*,\s*((?:\d+[\w-]*\s*,?\s*)?{STREET_WORD.pattern}[^.;,]*?"
                             r"(?:,?\s*(?:n[°o]s?\.?|numéros?)?\s*\d+[\w/-]*(?:\s*[-–à]\s*\d+)?)?)(?=\s*[.;,]|\s*$)",
                             rest, re.IGNORECASE)
            if addr:
                seat["address"] = clean(addr.group(1))
            at = AT_PERSON.search(rest)
            if at:
                who = person_at(text, end + at.end(), persons)
                if who:
                    seat["at"] = who
            used.append((m.start(), y))
            return seat, used + transfers_spans(text, deed, persons, seat)
    return seat, used + transfers_spans(text, deed, persons, seat)


def transfers_spans(text: str, deed: tuple[int, int], persons: list[dict], seat: dict) -> list[tuple[int, int]]:
    """ `Le siège social de Louvain est transporté de chez M. A chez M. B`: seat['transfers'] = [{seat, from, to}]. """
    used = []
    a, b = deed
    for m in TRANSFER.finditer(text, a, b):
        y = clause_end(text, m.start(), b)
        rest = text[m.end():y]
        item = {"seat": m.group("seat")} if m.group("seat") else {}
        frm = re.match(rf"(?i)de\s+chez\s+|de\s+(?=(?-i:[A-ZÀ-Ý]))", rest)
        k = 0
        if frm:
            if "chez" in frm.group(0).lower():
                item["from"] = person_at(text, m.end() + frm.end(), persons)
            else:
                c = re.match(CITY, rest[frm.end():])
                item["from"] = {"city": c.group(0)} if c else None
            k = frm.end()
        to = re.search(r"(?i)\bchez\s+|\b(?:à|vers)\s+(?=(?-i:[A-ZÀ-Ý]))", rest[k:])
        if to:
            if "chez" in to.group(0).lower():
                item["to"] = person_at(text, m.end() + k + to.end(), persons)
            else:
                c = re.match(CITY, rest[k + to.end():])
                item["to"] = {"city": c.group(0)} if c else None
        if item.get("from") or item.get("to"):
            seat.setdefault("transfers", []).append({k2: v for k2, v in item.items() if v})
            used.append((m.start(), y))
    return used


def surname_of(variant: str) -> str:
    return variant.split()[-1].strip(".,").lower() if variant.split() else ""


def contributions(text: str, deed: tuple[int, int], persons: list[dict]) -> tuple[dict, list[tuple[int, int]]]:
    """ {actor id: [{kind, amount | description}]} and the spans read. """
    out: dict[int, list[dict]] = {}
    used = []
    partners = [p for p in persons if p.get("type", "person") == "person"
                and {"partner", "founder", "incoming partner"} & set(p.get("roles", []))] or \
               [p for p in persons if p.get("type", "person") == "person" and "party" in p.get("roles", [])]
    a, b = deed

    def give(pid, item):
        if item not in out.setdefault(pid, []):
            out[pid].append(item)

    for m in (m for pattern in EACH for m in pattern.finditer(text, a, b)):
        for p in partners:
            give(p["id"], {"kind": "cash", "amount": clean(m.group("amount"))})
        used.append(m.span())
    named = set()
    for m in BY_EACH_OF.finditer(text, a, b):
        if not CAPITAL_CONTEXT.search(text[max(a, m.start() - 200):m.end()]):
            continue
        sur = m.group("surname").lower()
        hit = [p for p in partners if any(surname_of(v) == sur or (len(sur) > 5 and surname_of(v) and
                                          (sur.startswith(surname_of(v)) or surname_of(v).startswith(sur)))
                                          for v in p.get("name_variants", []))]
        for p in hit:
            give(p["id"], {"kind": "cash", "amount": clean(m.group("amount"))})
            named.add(p["id"])
        used.append(m.span())
    for m in BY_ONE.finditer(text, a, b):
        if not CAPITAL_CONTEXT.search(text[max(a, m.start() - 200):m.end()]):
            continue
        who = person_at(text, m.end(), persons)
        if who and "id" in who:
            give(who["id"], {"kind": "cash", "amount": clean(m.group("amount"))})
            named.add(who["id"])
            used.append(m.span())
    for m in BY_OTHERS.finditer(text, a, b):
        for p in partners:
            if p["id"] not in named:
                give(p["id"], {"kind": "cash", "amount": clean(m.group("amount"))})
        used.append(m.span())
    for m in BRINGS.finditer(text, a, b):  # `M. X apporte 5,000 francs`: the actor named just before the verb
        x, _ = sentence_around(text, m.start(), a, b)
        best = None
        for p in persons:
            for o in p.get("mentions", []):
                if x <= o["start"] and o["end"] <= m.start() and m.start() - o["end"] < 80 and \
                        (best is None or o["end"] > best[0]):
                    best = (o["end"], p["id"])
        if best and not re.search(r"(?i)chacun", text[best[0]:m.start()]):
            give(best[1], {"kind": "cash", "amount": clean(m.group("amount"))})
            used.append((best[0], m.end()))
    contributors = [p for p in persons if "contributor" in p.get("roles", [])]
    for m in IN_KIND.finditer(text, a, b):
        nxt = HEADING.search(text, m.end(), b)
        end = min(nxt.start() if nxt else b, m.end() + 1500)
        body = text[m.end():end]
        if body.lstrip().startswith(":"):  # a list: its items, each to its `;`
            items = [clean(re.split(r";|\n\s*\n", s, maxsplit=1)[0]) for s in LIST_ITEM.split(body.lstrip()[1:]) if clean(s)]
            desc = " ; ".join(items)
        else:
            desc = clean(re.split(r"[:;]|\bet\s+(?:spécialement|notamment)\b|(?<![A-Z])(?<!\bC)\.\s", body, maxsplit=1)[0])
        desc = re.sub(r"^(?:de\s+|d['’]\s*)", "", desc)
        if len(desc) > 300:
            desc = desc[:300].rsplit(" ", 1)[0] + " …"
        if desc:
            for p in contributors:
                give(p["id"], {"kind": "in kind", "description": desc})
            used.append((m.start(), m.end() + len(body[:300])))
    return out, used


def read(text: str, deed: tuple[int, int], statutes: tuple[int, int] | None, deed_iso: str | None,
         persons: list[dict]) -> dict:
    """ {object, term, seat, contributions, passages: {field: (start, end)}, spans} for the deed's own company. """
    spans = regions(text, statutes, deed)
    obj, obj_span = object_clause(text, spans)
    t, t_spans = term(text, spans, deed_iso)
    seat, s_spans = seat_clause(text, statutes, deed, persons)
    contrib, c_spans = contributions(text, deed, persons)
    passages = {"object": [obj_span] if obj_span else [], "term": t_spans, "seat": s_spans, "contributions": c_spans}
    return {"object": obj, "term": t, "seat": seat, "contributions": contrib,
            "passages": {k: v for k, v in passages.items() if v},
            "spans": [s for v in passages.values() for s in v]}
