""" Statute clauses of the deed's own company, read by their fixed formulas (no NER):

    object         `La société a pour objet …`, `ayant pour objet (spécial) …`, `a pour but …`: the whole clause, up
                   to the next article / title heading (in an extract without articles: to the end of the paragraph)
    term           duration (`Sa durée est de trente années`, `pour un terme de neuf années`), start (`commencera le
                   1er février 1880`, `prend cours aujourd'hui`, `à partir du jour de sa constitution` -> the deed date)
                   and end (`finira le 1er juillet 1888`, `finissant à la même époque l'an 1889`), only when written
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
from src.utils.gliner_utils.conventions import STREET_WORD, split_amount

HEADING = re.compile(r"(?:\b(?:Art(?:icle)?\.?|ART\.?)\s*\d+\s*(?:er|e|bis|ter)?\s*[.:—–-]|\bTITRE\s+[IVX\d]|\bCHAPITRE\s+[IVX\d])")
COMPANY = r"(?:la\s+(?:présente\s+)?société|cette\s+société|elle)"
OBJECT = re.compile(rf"(?i)\b(?:{COMPANY}\s+(?:a|aura)\s+pour\s+(?:objet|but)|ayant\s+pour\s+(?:objet|but)|"
                    rf"l['’]objet\s+de\s+la\s+société\s+(?:est|sera|consiste\s+(?:dans|en))|"
                    # `Le but de la société est l'achat, la manipulation …`, `La société a pour but`, Dutch `Het doel der
                    # maatschappij is`
                    rf"\ble\s+but\s+de\s+(?:la\s+)?(?:société|association)\s+(?:est|sera|consiste\s+(?:dans|en))|"
                    rf"\bhet\s+doel\s+(?:der|van\s+de)\s+(?:maatschappij|vennootschap|associatie)\s+is)"
                    rf"\s*(?:spécial|principal)?\s*[:,]?\s*|"
                    # an extract: `une société en nom collectif pour traiter les affaires de commission`, `…, et pour
                    # l'exploitation du commerce de chapellerie`; Dutch `eene maatschappij tot doel hebbende het …`
                    rf"(?P<purpose>(?:\bsociété\s+(?:en\s+nom\s+collectif|en\s+commandite(?:\s+simple|\s+par\s+actions)?|"
                    rf"anonyme|coopérative)\s*,?|,\s*et)\s+pour\s+(?=l['’]exploitation|traiter|le\s+commerce|la\s+fabrication|"
                    rf"l['’]achat|la\s+vente|la\s+publication|exploiter|faire\s+le|fabriquer|vendre|acheter|continuer|"
                    rf"entreprendre)|\b(?:tot|voor)\s+doel\s+hebbende\s*:?\s*)")
CITY = r"[A-ZÀ-Ý][\wà-ÿ'’]+(?:[-\s](?:sur|sous|lez|lès|en|le|la|les|de|du|aux?|Saint|Sainte)?-?[A-ZÀ-Ý][\wà-ÿ'’]+)*"
OBJECT_STOP = re.compile(r"(?<=[.;])\s+(?=Le\s+siège|La\s+durée|Sa\s+durée|La\s+(?:raison|firme|signature)\s+social|"
                         r"Le\s+capital|Le\s+fonds\s+social|La\s+société\s+(?:est\s+constituée|commence|prend|prendra|a\s+pris|"
                         r"aura\s+une\s+durée|a\s+son\s+siège)|Elle\s+(?:aura|a\s+son|commence|prend)|Les\s+commissaires|"
                         r"Le\s+conseil|Les\s+administrateurs|L['’]assemblée|La\s+société\s+est\s+(?:en\s+(?:nom|commandite)|anonyme)|"
                         r"Elle\s+(?:prend|prendra|porte)\s+la\s+(?:firme|raison|dénomination))|"
                         r",\s*(?:elle\s+)?(?:a\s+établi|aura\s+(?:une\s+durée|son\s+siège)|a\s+son\s+siège|est\s+et\s+demeure|"
                         r"est\s+dissoute|sera\s+dissoute)\b|"
                         r",\s*(?:pour\s+(?:le|un)\s+terme|pour\s+une\s+durée|et\s+ce\s+aux\s+conditions|sous\s+la\s+(?:raison|firme)|"
                         r"onder\s+firma|op\s+de\s+volgende\s+wijze)\b|"
                         r",?\s*(?:établie?|constituée?)\s+(?:sous\s+la\s+(?:raison|firme|dénomination)|par\s+acte)\b|"
                         # `…, suivant acte passé devant le notaire Toussaint, …, et dûment publié`: the act, not the object
                         r",\s*(?:suivant|par|aux\s+termes\s+d['’]un)\s+(?:acte|contrat)\s+(?:sous\s+seing|passé|reçu|avenu|du|en\s+date)\b|"
                         r"(?<=[.;])\s+(?=Dat\s+(?:deze|de)\s+(?:vereeniging|maatschappij|vennootschap|associatie|zetel|firma)\b)|"
                         r"\s*[(\[]\s*\d+\s*l(?:ig|ignes?|ng)\.?\s*[)\]]")  # `(125 lig.)`: the end of the notice
NOT_COMPANY = re.compile(r"(?i)année\s+sociale|exercice|bilan|assemblée|fonctions|mandat|prêts?|bail|location|concession")

YEARS = r"(?P<n>\d+|[a-zà-ÿ-]+(?:\s+(?:et\s+|en\s+)?[a-zà-ÿ-]+){0,3}?)\s+(?:(?:achtereenvolgende|naeenvolgende|opeenvolgende|" \
        r"consécutives|consécutifs|entières|entiers)\s+)?(?P<unit>ans|années|année|mois|jaren|jaar|maanden)\b" \
        r"(?P<half>\s+et\s+demi)?"
DURATION = re.compile(rf"(?i)(?:\bdurée\s+(?:de\s+la\s+société\s+)?(?:est|sera)\s+(?:fixée\s+)?(?:à|de)\s+|"
                      rf"\baura\s+une\s+durée\s+de\s+|\bpour\s+(?:un\s+terme|le\s+terme|une\s+durée|un\s+temps)\s+de\s+|"
                      rf"\bdurée\s+de\s+l['’]association\s+(?:est|sera)\s+(?:fixée\s+)?(?:à|de)\s+|"
                      rf"\bvoor\s+een\s+(?:tijdvak|termijn|tijd|duur)\s+van\s+|\baangegaan\s+voor\s+|"
                      rf"\b(?:constituée|contractée|formée)\s+pour\s+(?!un\s+terme|une\s+durée|un\s+temps)){YEARS}")
START = re.compile(r"(?i)\b(?:commencera|commence|a\s+commencé|prendra\s+cours|prend\s+cours|a\s+pris\s+cours|prenant\s+cours|"
                   r"ont\s+pris\s+cours|prendront\s+cours|ayant\s+pris\s+cours|courra|courront|à\s+part-?\s?t?ir\s+du|"
                   r"à\s+dater\s+du|te\s+rekenen\s+(?:van|vanaf)|ingaande(?:\s+(?:met|op))?|beginnende(?:\s+met)?|"
                   r"(?:is\s+)?begonnen\s+met|aanvang\s+genomen\s+hebbende\s+met)\b\s*")
END = re.compile(r"(?i)\b(?:finira|finissant|finissent|pour\s+finir|expirera|expirant|prendra\s+fin|se\s+terminera|"
                 r"pour\s+se\s+terminer|se\s+terminant|eindigende|eindigen\s+zal\s+op|"
                 r"jusqu['’]au)\b\s*")
DISSOLVED = re.compile(r"(?i)dissou|liquidation|mise\s+en\s+liquidation")  # `est dissoute à partir du …`: no term
TODAY = re.compile(r"(?i)^(?:à\s+(?:dater|partir)\s+)?(?:d['’]|de\s+)?(?:aujourd['’]\s*hui|ce\s+jour|heden|dezen\s+dag|la\s+date\s+(?:de\s+ce\s+jour|des\s+"
                   r"présentes|du\s+présent\s+acte)|(?:du\s+|le\s+)?jour\s+de\s+(?:sa|la)\s+constitution|(?:la\s+)?date\s+"
                   r"de\s+(?:sa|la)\s+constitution|(?:ce|le)\s+jour\s+même|(?:de\s+)?dagteekening\s+(?:der|van\s+de)\s+akt(?:i)?e|"
                   r"(?:den\s+)?datum\s+(?:der|van\s+de)\s+akt(?:i)?e)")
# `pour une durée illimitée`, Dutch `voor onbepaalden tijd`
UNLIMITED = re.compile(r"(?i)\b(?:pour\s+(?:une\s+durée|un\s+terme|un\s+temps)\s+illimitée?|durée\s+illimitée|"
                       r"voor\s+(?:eenen\s+|een\s+)?onbepaalde?n?\s+(?:tijd|duur))\b")
SAME_TIME = re.compile(r"(?i)^(?:à\s+)?la\s+même\s+(?:époque|date)\s+(?:de\s+)?l['’]an(?:née)?\s+(\d{4})")

SEAT = re.compile(rf"(?i)siège\s+(?:social\s+|de\s+la\s+société\s+)?(?:est|sera)\s+(?:fixé|établi|situé)?\s*(?:à|au|en)\s+(?=[A-ZÀ-Ý])|"
                  rf"{COMPANY}\s+(?:a|aura)\s+(?:son\s+)?siège\s+(?:social\s+)?(?:à|au|en)\s+(?=[A-ZÀ-Ý])|"
                  rf"zetel\s+(?:der|van\s+de|van\s+deze)\s+(?:maatschappij|vennootschap)\s+(?:is|zal\s+zijn)\s+(?:gevestigd\s+)?"
                  rf"te\s+(?=[A-ZÀ-Ý])|"
                  rf"dont\s+le\s+siège\s+(?:social\s+)?(?:est|sera)\s+(?:fixé|établi)?\s*à\s+(?=[A-ZÀ-Ý])|"
                  rf"a\s+établi\s+son\s+siège\s+(?:social\s+)?à\s+(?=[A-ZÀ-Ý])|"
                  rf"\bzetel\s+te\s+(?=[A-ZÀ-Ý][\wà-ÿ'’-]+\s+hebbende)")  # `onder de firma: X, zetel te Antwerpen hebbende`
OWN_SEAT_ONLY = re.compile(rf"(?i)siège\s+(?:social|de\s+la\s+société)|^{COMPANY}\s|zetel")  # outside the statutes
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
APPORT_OF = re.compile(r"(?i)\bl['’]apport\s+(?:social\s+)?de\s+")
CONSISTS = re.compile(r"(?i)\bconsist(?:e|era|ent|eront)\b\s*(?:,\s*outre\s+[^,]{3,80},)?\s*(?::\s*)?")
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
            if m.group("purpose") and m.group(0).lstrip().startswith(",") and \
                    not re.search(r"(?i)raison\s+sociale|firme|société|association", text[max(a, m.start() - 150):m.start()]):
                continue  # `…, et pour …` only right after the firm of the company
            nxt = HEADING.search(text, m.end(), b)
            end = min(nxt.start() if nxt else b, m.end() + 3000)
            if not HEADING.search(text, max(a, m.start() - 3000), m.start()) and not (nxt and nxt.start() - m.end() < 3000):
                seg = text[m.end():end]
                para = re.search(r"\.[\s»”\"]*\n", seg)  # an extract without articles: the paragraph
                if para and re.match(r"\s*:?\s*(?:[A-H]\.|1\s*°)\s", seg[:8]):
                    pos = para.end()  # a lettered / numbered list (`voor doel hebbende : A. … B. … E. …`): its items
                    while re.match(r"\s*(?:[A-H]\.|\d{1,2}\s*°)\s", seg[pos:pos + 6]):
                        nxt_para = re.search(r"\.[\s»”\"]*\n", seg[pos:])
                        pos = pos + nxt_para.end() if nxt_para else len(seg)
                        if not nxt_para:
                            break
                    end = m.end() + pos
                else:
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
    current = re.match(r"(?i)(?:à\s+part-?\s?t?ir\s+du\s+|à\s+dater\s+du\s+)?((?:\d{1,2}(?:er)?|[a-zé-]+)\s+[a-zéû]+)\s+courant\b", window)
    if current and deed_iso:  # `à partir du 1er janvier courant`: the deed's year
        iso, written = parse_date(f"{current.group(1)} {deed_iso[:4]}")
        if iso:
            return {"text": clean(current.group(0)), "iso": iso}, skip + current.end()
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
            span = re.match(r"\s*,?\s*du\s+(.{4,45}?)\s+au\s+(.{4,45}?)(?=[,.;]|$)", rest)
            if span:  # `pour le terme de deux années, du 1er janvier 1880 au 31 décembre 1881`
                for key, words in (("start", span.group(1)), ("end", span.group(2))):
                    iso, written = parse_date(words)
                    if iso:
                        out[key] = {"text": clean(written), "iso": iso}
                used.append((m.end(), m.end() + span.end()))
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
    if "duration" not in out:  # `prorogé ladite société pour une durée illimitée, à partir du 1er janvier courant`
        for a, b in spans:
            m = UNLIMITED.search(text, a, b)
            if m and not NOT_COMPANY.search(text[sentence_around(text, m.start(), a, b)[0]:m.start()]):
                out["duration"] = "illimitée" if not re.search(r"(?i)voor", m.group(0)) else clean(m.group(0)[5:])
                used.append(m.span())
                s_ = START.search(text, m.end(), clause_end(text, m.start(), b))
                if s_ and "start" not in out:
                    when, _ = iso_date(text[s_.start():clause_end(text, m.start(), b)] if re.search(r"(?i)à\s+part", s_.group(0))
                                       else text[s_.end():clause_end(text, m.start(), b)], deed_iso)
                    if when:
                        out["start"] = when
                break
    out.pop("_years", None)  # an end that is not written is not computed (domain review: not relevant)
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
            rest = text[end:y]
            seat.update(place_parts(rest))
            addr = street_address(rest)
            if addr:
                seat["address"] = addr
            at = AT_PERSON.search(rest)
            if at:
                who = person_at(text, end + at.end(), persons)
                if who:
                    seat["at"] = who
            used.append((m.start(), y))
            for other in SEAT.finditer(text, y, b):  # a second seat: `Elle a siège à Paris sous la firme …`
                o = re.match(CITY, text[other.end():b])
                if o and re.match(rf"(?i){COMPANY}\s", other.group(0)) and o.group(0) != seat["city"] and \
                        o.group(0) not in seat.get("others", []):
                    seat.setdefault("others", []).append(o.group(0))
                    used.append((other.start(), other.end() + o.end()))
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


COUNTRIES = (r"Belgique|France|Pays-Bas|Hollande|Allemagne|Prusse|Angleterre|Grande-Bretagne|Ecosse|Écosse|Irlande|"
             r"Luxembourg|Espagne|Portugal|Italie|Russie|Suisse|Autriche(?:-Hongrie)?|Hongrie|États-Unis|Etats-Unis|"
             r"Amérique|Congo|Égypte|Egypte|Turquie|Grèce|Roumanie|Bulgarie|Serbie|Suède|Norvège|Danemark|Brésil|"
             r"Argentine|Chili|Pérou|Mexique|Canada|Chine|Japon|Indes|Algérie|Tunisie|Maroc")
PLACE_NAME = r"(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+(?:[\s-](?:et|sur|lez|lès|en|de|du)?[\s-]?(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)*"


def place_parts(after_city: str) -> dict:
    """ arrondissement, province and country written after a city (`Malines (province d'Anvers, Belgique)`, `Ethe,
        arrondissement judiciaire d'Arlon, province de Luxembourg`), up to the end of the clause. """
    out = {}
    m = re.search(rf"(?i)\barrondissement\s+(?:judiciaire\s+|administratif\s+)?(?:de\s+|d['’]\s*)({PLACE_NAME})", after_city)
    if m:
        out["arrondissement"] = m.group(1)
    m = re.search(rf"(?i)\bprovince\s+(?:de\s+|d['’]\s*|du\s+)({PLACE_NAME})", after_city)
    if m:
        out["province"] = m.group(1)
    for m in re.finditer(rf"\b({COUNTRIES})\b", after_city):
        if not re.search(r"(?i)(?:province|arrondissement[\w\s]*?)\s+(?:de|du|d['’])\s*$", after_city[:m.start()]):
            out["country"] = m.group(1)
            break
    return out


ADDRESS = re.compile(rf"^\s*(?:\([^)]*\))?\s*,\s*((?:\d+[\w-]*\s*,?\s*)?{STREET_WORD.pattern}[^.;,]*?"
                     r"(?:,?\s*(?:n[°o º]s?\.?|numéros?)?\s*\d+[\w/-]*(?:\s*[-–à]\s*\d+)?)?)(?=\s*[.;,]|\s*$)",
                     re.IGNORECASE)


def street_span(after_city: str) -> tuple[int, int] | None:
    """ (start, end) in `after_city` of the street address right after a city (`, rue Saint-Lazare, n° 110`,
        `, 127, avenue du Sud`). """
    addr = ADDRESS.search(after_city)
    if not addr:
        return None
    a, b = addr.span(1)
    while b > a and after_city[b - 1] in " ,;.:\n":
        b -= 1
    return a, b


def street_address(after_city: str) -> str | None:
    span = street_span(after_city)
    return clean(after_city[span[0]:span[1]]) if span else None


def surname_of(variant: str) -> str:
    return variant.split()[-1].strip(".,").lower() if variant.split() else ""


def contributions(text: str, deed: tuple[int, int], persons: list[dict]) -> tuple[dict, list[tuple[int, int]]]:
    """ {actor id: [{kind: cash, amount, currency} | {kind: in kind, description}]} and the spans read. """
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
            give(p["id"], {"kind": "cash", **split_amount(clean(m.group("amount")))})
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
            give(p["id"], {"kind": "cash", **split_amount(clean(m.group("amount")))})
            named.add(p["id"])
        used.append(m.span())
    for m in BY_ONE.finditer(text, a, b):
        if not CAPITAL_CONTEXT.search(text[max(a, m.start() - 200):m.end()]):
            continue
        who = person_at(text, m.end(), persons)
        if who and "id" in who:
            give(who["id"], {"kind": "cash", **split_amount(clean(m.group("amount")))})
            named.add(who["id"])
            used.append(m.span())
    for m in BY_OTHERS.finditer(text, a, b):
        for p in partners:
            if p["id"] not in named:
                give(p["id"], {"kind": "cash", **split_amount(clean(m.group("amount")))})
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
            give(best[1], {"kind": "cash", **split_amount(clean(m.group("amount")))})
            used.append((best[0], m.end()))
    for m in APPORT_OF.finditer(text, a, b):  # `L'apport de Mlle X consiste … dans une somme de 10,000 francs`
        who = person_at(text, m.end(), persons)
        consist = CONSISTS.search(text, m.end(), min(b, m.end() + 120))
        if not who or "id" not in who or not consist:
            continue
        body = text[consist.end():min(b, consist.end() + 600)]
        cash = re.match(rf"(?i)[^.;]{{0,120}}?\b(?:une\s+|la\s+)?somme\s+de\s+{AMOUNT}", body)
        if cash:
            give(who["id"], {"kind": "cash", **split_amount(clean(cash.group("amount")))})
            used.append((m.start(), consist.end() + cash.end()))
            continue
        desc = clean(re.split(r"\n\s*\n|(?<![A-Z])\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", body.lstrip(" :"), maxsplit=1)[0])
        desc = re.sub(r"^(?:[A-Z]\.\s*)?(?:dans|en)\s+", "", desc)
        if len(desc) > 300:
            desc = desc[:300].rsplit(" ", 1)[0] + " …"
        if desc:
            give(who["id"], {"kind": "in kind", "description": desc})
            used.append((m.start(), consist.end() + len(desc)))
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


MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12}
MONTH = r"(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[ûu]t|septembre|octobre|novembre|d[ée]cembre)"
DAY = r"(?:1er|1\s*\^\s*\{\s*er\s*\}|premier|\d{1,2}|trente(?:\s+et\s+un)?|vingt(?:-\w+|\s+et\s+un)?|quinze|dix|[a-z]+-?\w*)"
DAY_MONTH = rf"(?P<day>{DAY})\s+(?P<month>{MONTH})(?!\s+(?:mil|1[89]\d\d))"
# the end of the financial year: `Le bilan est arrêté au 30 septembre de chaque année`, `Au 31 décembre de chaque année
# …, les livres de la société sont arrêtés`, `L'année sociale commence le 1er juillet et finit le 30 juin`
YEAR_END = [re.compile(rf"(?i)\b(?:bilan|inventaire|comptes|écritures|livres)\b[^.;]{{0,60}}?\b(?:arrêtée?s?|clôturée?s?|"
                       rf"dressée?s?|fait|établie?s?)\s+(?:au|le)\s+{DAY_MONTH}"),
            re.compile(rf"(?i)\b(?:au|le)\s+{DAY_MONTH}\s+de\s+chaque\s+année[^.;]{{0,120}}?\b(?:bilan|inventaire|"
                       rf"livres|écritures|comptes)"),
            re.compile(rf"(?i)\b(?:année|exercice)\s+sociale?\b[^.;]{{0,80}}?\b(?:finit|finira|se\s+termine|se\s+terminera|"
                       rf"prend\s+fin|expire|est\s+clôturée?|se\s+clôture)\s+(?:au|le)\s+{DAY_MONTH}"),
            re.compile(rf"(?i)\bclôture\s+de\s+l['’](?:exercice|année)\s+sociale?\b[^.;]{{0,40}}?\bfixée\s+(?:au|le)\s+"
                       rf"{DAY_MONTH}")]
WEEKDAY = r"(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|jour\s+ouvrable)"
ORDINAL = r"(?:premier|première|deuxième|second|seconde|troisième|quatrième|dernier|dernière|\d{1,2}\s*(?:e|ème|er))"
WHEN = re.compile(rf"(?i)\b(?:le\s+|la\s+)?(?:{ORDINAL}\s+{WEEKDAY}\s+(?:du\s+mois\s+)?(?:de\s+|d['’]\s*)(?P<m1>{MONTH})|"
                  rf"{DAY_MONTH}|(?:en|au\s+mois\s+de|au\s+mois\s+d['’]|dans\s+le\s+(?:courant\s+du\s+)?mois\s+(?:de\s+|d['’])|"
                  rf"dans\s+la\s+(?:première|seconde|deuxième)\s+quinzaine\s+(?:de\s+|d['’])|courant)\s*(?P<m2>{MONTH}))"
                  r"(?:\s+de\s+chaque\s+année)?(?:\s*,?\s*à\s+(?:\d{1,2}|une|deux|trois|onze|midi|dix)\s*(?:heures?|h\.?)(?:\s+(?:du\s+matin|de\s+relevée|"
                  r"de\s+l['’]après-midi|et\s+demie))?)?")
ANNUAL_MEETING = re.compile(r"(?i)\bassemblée(?:\s+générale)?(?!\s+(?:générale\s+)?extraordinaire)"
                            r"(?:\s+(?:ordinaire|annuelle|statutaire))?\b")
MEETING_HELD = re.compile(r"(?i)\b(?:se\s+réuni\w*|a\s+lieu|aura\s+lieu|se\s+tien\w*|sera\s+tenue|est\s+tenue|il\s+sera\s+tenu|"
                          r"il\s+est\s+tenu|se\s+réunira|est\s+convoquée|chaque\s+année|annuellement)\b")
# profit distribution: `L'excédent favorable du bilan … constitue le bénéfice net. Ce bénéfice est réparti comme suit :`
PROFIT = re.compile(r"(?i)\b(?:bénéfices?\s+nets?|excédant\s+favorable|excédent\s+favorable|sur\s+ce\s+bénéfice|"
                    r"produits?\s+nets?)\b[^:]{0,250}?:")
ITEM_MARK = re.compile(r"(?:^|\n|;\s+)\s*(\d{1,2})\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?)\s*")
# voting rights: `Chacun a autant de voix qu'il a d'actions, mais personne ne peut prendre part au vote pour …`
VOTES = re.compile(r"(?i)\b(?:autant\s+de\s+voix\s+qu['’](?:il|elle)s?\s+(?:a|ont|possède|représente)|"
                   r"(?:chaque|toute)\s+action\s+(?:donne|confère)\s+droit\s+à\s+(?:une|\w+)\s+voix|"
                   r"(?:une|1)\s+voix\s+par\s+(?:\w+\s+){0,3}actions?|actions?\s+donnent?\s+droit\s+à\s+(?:une|\w+)\s+voix)")
VOTE_LIMIT = re.compile(r"(?i)^\s*(?:nul|personne|aucun\s+actionnaire|toutefois|néanmoins)\b[^.]{0,200}?\bvo(?:te|ix)\b")


def day_month(m: re.Match, month_group: str = "month") -> dict:
    """ {text, month, day} of a `<day> <month>` match (day only when written as a number or `premier`). """
    month = MONTHS.get((m.group(month_group) or "").lower())
    out = {"text": clean(m.group(0)), "month": month}
    day = m.groupdict().get("day")
    if day:
        d = re.match(r"(\d{1,2})|1er|premier", day.lower())
        n = int(d.group(1)) if d and d.group(1) else 1 if d else number(day)
        if n and 1 <= n <= 31:
            out["day"] = n
    return out


def financial_year_end(text: str, spans: list[tuple[int, int]]) -> tuple[dict | None, tuple[int, int] | None]:
    for a, b in spans:
        for pattern in YEAR_END:
            m = pattern.search(text, a, b)
            if m:  # the date of the pattern (`commence le 1er janvier et finit le 31 décembre`: the end)
                out = day_month(m)
                out["text"] = clean(f"{m.group('day')} {m.group('month')}")
                return out, m.span()
    return None, None


def general_meeting(text: str, spans: list[tuple[int, int]]) -> tuple[dict | None, tuple[int, int] | None]:
    """ When the ordinary (annual) general meeting is held: `Chaque année, le troisième mardi de décembre, il sera
        tenu une assemblée générale ordinaire`, `L'assemblée générale annuelle se réunit le 15 mars à 2 heures`;
        not a one-off date (`La première assemblée générale aura lieu le 21 décembre 1880`). """
    for a, b in spans:
        for m in ANNUAL_MEETING.finditer(text, a, b):
            x, y = sentence_around(text, m.start(), a, b)
            sentence = text[x:y]
            if not MEETING_HELD.search(sentence) or re.search(r"(?i)\bpremière\s+assemblée|extraordinaire", sentence[:m.end() - x + 40]) \
                    or re.search(r"(?i)\breprésenter\b|procuration|mandataire", sentence):
                continue  # a one-off meeting (a proxy for `l'assemblée … qui aura lieu le mardi quinze juin courant`)
            when = next((w for w in WHEN.finditer(sentence)
                         if not re.match(r"\s*,?\s*(?:mil|1[89]\d\d|courant|prochain|dernier)", sentence[w.end():w.end() + 10])
                         and not re.search(r"(?i)(?:clôture|exercice|bilan|arrêtée?s?|fixée)[^.;]{0,40}$",
                                           sentence[max(0, w.start() - 60):w.start()])), None)
            if not when:
                continue
            out = day_month(when, "month" if when.group("month") else "m1" if when.group("m1") else "m2")
            out["text"] = clean(when.group(0))
            return out, (x, y)
    return None, None


def profit_distribution(text: str, spans: list[tuple[int, int]]) -> tuple[list | None, tuple[int, int] | None]:
    """ The items of the profit distribution clause in order and as written; an item that ends with `:` (`3° 25 p. c.
        du restant à distribuer comme suit :`) holds the lines after it as its sub-items. """
    for a, b in spans:
        for m in PROFIT.finditer(text, a, b):
            nxt = HEADING.search(text, m.end(), b)
            end = min(nxt.start() if nxt else b, m.end() + 3000)
            marks = [k for k in ITEM_MARK.finditer(text, m.end(), end)]
            if len(marks) < 2 or marks[0].start() - m.end() > 40 or marks[0].group(1) != "1":
                continue
            items, stop = [], marks[0].start()
            for k, mk in enumerate(marks):
                if k and int(mk.group(1)) != int(marks[k - 1].group(1)) + 1:
                    break  # another list
                upto = marks[k + 1].start() if k + 1 < len(marks) else end
                body = text[mk.end():upto]
                head = re.match(r"[^:\n]*?:", body)
                if head and not re.match(r"\s*\n\s*\n", body[head.end():head.end() + 1] or "x"):
                    sub = [clean(x).rstrip(".") for x in re.split(r";|\n", body[head.end():]) if clean(x)]
                    sub = [x for x in sub if not re.match(r"(?i)(?:les|le|la|l['’]|art)\b", x) or len(sub) == 1]
                    title = clean(head.group(0)).rstrip(":").strip()
                    items.append({"text": title, "items": sub} if len(sub) > 1 else f"{title} : {sub[0]}" if sub
                                 else title)
                else:
                    para = re.search(r"\n\s*\n|(?<=[a-zà-ÿ0-9)])\.\s+(?=[A-ZÀ-Ý])", body)
                    items.append(clean(body[:para.start()] if para else body).rstrip("."))
                stop = upto if k + 1 < len(marks) else mk.end() + (para.start() if not head and para else len(body))
            if len(items) >= 2:
                return items, (m.start(), stop)
    return None, None


def voting_rights(text: str, spans: list[tuple[int, int]]) -> tuple[str | None, tuple[int, int] | None]:
    """ The clause on the shareholders' votes, as written, with the limit that follows it (`nul ne peut prendre part
        au vote pour plus de …`). """
    for a, b in spans:
        m = VOTES.search(text, a, b)
        if not m:
            continue
        x, y = sentence_around(text, m.start(), a, b)
        nx, ny = sentence_around(text, y + 1, a, b) if y < b else (y, y)
        if VOTE_LIMIT.match(text[y:ny]):
            y = ny
        clause = re.sub(r"^(?:Art(?:icle)?\.?\s*\d+\s*(?:er|e)?\s*[.:—–-]\s*)", "", clean(text[x:y]))
        return clause.rstrip("."), (x, y)
    return None, None


def read(text: str, deed: tuple[int, int], statutes: tuple[int, int] | None, deed_iso: str | None,
         persons: list[dict]) -> dict:
    """ {object, term, seat, contributions, financial_year_end, general_meeting, profit_distribution, voting_rights,
        passages: {field: (start, end)}, spans} for the deed's own company. """
    spans = regions(text, statutes, deed)
    obj, obj_span = object_clause(text, spans)
    t, t_spans = term(text, spans, deed_iso)
    seat, s_spans = seat_clause(text, statutes, deed, persons)
    contrib, c_spans = contributions(text, deed, persons)
    year_end, y_span = financial_year_end(text, spans)
    meeting, m_span = general_meeting(text, spans)
    profit, p_span = profit_distribution(text, spans)
    votes, v_span = voting_rights(text, spans)
    passages = {"object": [obj_span] if obj_span else [], "term": t_spans, "seat": s_spans, "contributions": c_spans,
                "financial_year_end": [y_span] if y_span else [], "general_meeting": [m_span] if m_span else [],
                "profit_distribution": [p_span] if p_span else [], "voting_rights": [v_span] if v_span else []}
    return {"object": obj, "term": t, "seat": seat, "contributions": contrib, "financial_year_end": year_end,
            "general_meeting": meeting, "profit_distribution": profit, "voting_rights": votes,
            "passages": {k: v for k, v in passages.items() if v},
            "spans": [s for v in passages.values() for s in v]}
