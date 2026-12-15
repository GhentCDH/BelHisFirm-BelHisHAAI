""" What a deed does, apart from what it mentions: the main act and the secondary acts, the deed's own date and place
    (its closing formula), form (notarial or private), registration and deposit, and the earlier acts it cites.

    Only the deed section counts (see linker.sections: not the annexed procurations), and a sentence of the statutes
    that is conditional (`En cas de dissolution …`, `la société peut être prorogée …`) is not an act of the deed. With
    a Moniteur header (`4673. — Name, legal form, à City. — Dissolution.`) the header's act is the main act.
"""

import re

from src.utils.gliner_utils.conventions import AMOUNT, split_amount

MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12,
          # Dutch (`den achtsten januari achttien honderd en tachentig`)
          "januari": 1, "januarij": 1, "februari": 2, "februarij": 2, "maart": 3, "april": 4, "mei": 5, "juni": 6,
          "junij": 6, "juli": 7, "julij": 7, "augustus": 8, "september": 9, "oktober": 10, "october": 10,
          "november": 11, "december": 12}
MONTH = r"(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[ûu]t|septembre|octobre|novembre|d[ée]cembre|" \
        r"januarij?|februarij?|maart|april|mei|junij?|julij?|augustus|september|o[ck]tober|november|december)"
UNITS = {"zéro": 0, "un": 1, "une": 1, "premier": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
         "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
         "quinze": 15, "seize": 16, "vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50,
         "soixante": 60, "septante": 70, "octante": 80, "huitante": 80, "nonante": 90,
         # Dutch: `negen-en-veertig`, `achttien honderd en tachentig` (honderd / duizend: see number())
         "een": 1, "één": 1, "twee": 2, "drie": 3, "vier": 4, "vijf": 5, "zes": 6, "zeven": 7, "acht": 8,
         "negen": 9, "tien": 10, "elf": 11, "twaalf": 12, "dertien": 13, "veertien": 14, "vijftien": 15,
         "zestien": 16, "zeventien": 17, "achttien": 18, "negentien": 19, "twintig": 20, "dertig": 30,
         "veertig": 40, "vijftig": 50, "zestig": 60, "zeventig": 70, "tachtig": 80, "tachentig": 80,
         "negentig": 90, "eerste": 1, "eersten": 1, "tweede": 2, "tweeden": 2, "derde": 3, "derden": 3}
DUTCH_ORDINAL = re.compile(r"(?:sten|ste|den|de)$")  # `achtsten` -> acht, `twintigsten` -> twintig
NUMBER_WORDS = r"(?:[a-zéèû]+(?:[\s-]+(?:et[\s-]+)?[a-zéèû]+)*)"

# main act types by priority, with their operative phrases (present tense, not a clause of the statutes)
ACTS = [
    ("constitution", r"il\s+est\s+formé|est\s+formée\s+(?:par\s+les\s+présentes|entre)|forment\s+(?:entre\s+eux\s+)?une\s+"
                     r"société|constituent\s+(?:entre\s+eux\s+)?une\s+société|(?:déclarent|ont\s+déclaré)\s+(?:constituer|"
                     r"former)|ont\s+arrêté\s+(?:ainsi\s+qu['’]il\s+suit\s+)?les\s+statuts|"
                     # `Lesquels voulant former entre eux … une société en nom collectif`, `Il a été formé entre : …`
                     r"(?:voulant|veulent|désirant|désirent|ont\s+résolu\s+de|décident\s+de)\s+(?:former|constituer)\b"
                     r"[^.;]{0,160}?\bsociété|(?:il\s+a\s+été|il\s+est)\s+formée?\b[^.;]{0,60}?\bentre\b|"
                     # `ont formé une société en nom collectif`, `ont déclaré avoir constitué entre eux`, `Extrait d'acte
                     # d'association`, `former entre elles un contrat de société`
                     r"\bont\s+formé\s+(?:entre\s+(?:eux|elles)\s+)?une\s+société|(?:déclarent|ont\s+déclaré)\s+avoir\s+"
                     r"(?:constitué|formé)|\bacte\s+d['’]association\b|(?:former|forment|formé)\s+(?:entre\s+(?:eux|elles)\s+)?"
                     r"un\s+contrat\s+de\s+société|"
                     # Dutch: `verklaren bij deze aan te gaan eene maatschappij`, `richten op eene vennootschap`
                     r"\baan\s+te\s+gaan\s+eene?\s+(?:maatschappij|vennootschap)|\b(?:gaan|richten)\s+(?:bij\s+deze\s+)?"
                     r"(?:onder\s+(?:hen|elkander)\s+)?eene?\s+(?:maatschappij|vennootschap)|\bop\s+te\s+richten\s+eene?\s+"
                     r"(?:maatschappij|vennootschap)|"
                     # `Er is tusschen de ondergeteekenden : … Eene associatie … aangegaan`, `tusschen hun gemaakt hebben
                     # eene bijzondere maatschappij`
                     r"\beene?\s+(?:associatie|maatschappij|vennootschap|vereeniging)\b[^.;:]{0,200}?\baangegaan\b|"
                     r"\baangegaan\s+voor\s+(?:\d+|\w+)\s+(?:\w+\s+)?jaren\b|"
                     r"\b(?:gemaakt|aangegaan|opgericht)\s+(?:hebben|heeft)\s+eene?\s+(?:\w+\s+)?(?:maatschappij|vennootschap|"
                     r"associatie|vereeniging)|"
                     # `Ont, par ces présentes, constitué entre eux une société`, `ont fondé, sous la firme …, une société`
                     r"\bont\s*,?\s*(?:par\s+(?:ces|les)\s+présentes\s*,?\s*)?constitué\s+(?:entre\s+(?:eux|elles)\s+)?une\s+"
                     r"(?:société|association)|\bont\s+fondé\b[^.;]{0,100}?\b(?:société|association)"),
    ("dissolution", r"est\s+dissoute|(?:prononcent|prononce|décident|décide|décidé)\s+(?:la\s+)?dissolution|"
                    r"déclarent\s+dissoudre|\bis\s+ontbonden|\bverklaren\s+(?:te\s+)?ontbinden"),
    ("merger", r"(?:décide|décident|approuve|approuvent)\s+(?:la\s+)?fusion|absorbe\b"),
    ("modification of statutes", r"(?:apporte|apportent|décide\s+d['’]apporter)\s+(?:aux\s+statuts|les\s+modifications)|"
                                 r"(?:sont|est)\s+modifiée?s?\s+comme\s+suit|modifi(?:e|ent)\s+(?:comme\s+suit\s+)?"
                                 r"l['’]article|avec\s+les\s+modifications\s+suivantes|"
                                 # `voulant modifier leur contrat social`, `remplacer cet article 4 par la disposition suivante`
                                 r"\bvoulant\s+(?:modifier|abroger)\s+(?:leur|le|les|l['’])\s*(?:contrat|statuts|acte|article)|"
                                 r"\bremplacer\s+(?:cet|l['’]|ledit)\s*article|\bacte\s+modificatif\b"),
    ("partner withdrawal", r"se\s+retire(?:nt)?\s+de\s+la\s+société|(?:cède|cèdent)\s+(?:sa|leur)s?\s+parts?\s+(?:sociales?\s+)?à|"
                           r"s['’]est\s+retirée?\s+de\s+(?:ladite|la|cette)\s+société|(?:n['’]est|ne\s+sont)\s+plus\s+associée?s?|"
                           r"(?:treedt|treden|is)\s+(?:uit\s+de\s+(?:maatschappij|vennootschap)\s+getreden|uit\s+de\s+"
                           r"(?:maatschappij|vennootschap))"),
    ("approval of accounts", r"(?:adopte|approuve|a\s+adopté|a\s+approuvé|ont\s+approuvé)\s+(?:à\s+l['’]unanimité\s+)?"
                             r"(?:le\s+bilan|les\s+comptes)"),
    ("capital increase", r"(?:augmente|porte|décide\s+d['’]augmenter)\s+le\s+capital|capital\s+(?:social\s+)?est\s+"
                         r"(?:augmenté|porté)"),
    ("capital reduction", r"(?:réduit|décide\s+de\s+réduire)\s+le\s+capital|capital\s+(?:social\s+)?est\s+réduit"),
    ("prorogation", r"(?:proroge|prorogent|décide\s+de\s+proroger)\s+(?:la\s+durée|la\s+société)|durée\s+de\s+la\s+"
                    r"société\s+est\s+prorogée|"
                    # `sera par les présentes continuée et renouvelée pour un nouveau terme de dix années`
                    r"\b(?:continuée|renouvelée|prolongée|prorogée)\s+(?:et\s+(?:continuée|renouvelée|prolongée|prorogée)\s+)?"
                    r"pour\s+un\s+(?:nouveau\s+)?terme|\bprolonge(?:nt)?\s+(?:la\s+durée|la\s+société)|"
                    r"\bverlengd\s+voor\b|\bverlengen\s+(?:den\s+duur|de\s+maatschappij)"),
    ("closure of liquidation", r"clôtur\w+\s+(?:de\s+)?la\s+liquidation|liquidation\s+est\s+(?:close|clôturée)|"
                               r"déclar\w*\s+la\s+liquidation\s+(?:close|clôturée|terminée)|"
                               r"(?:donnent|donne|donné|accordent|accorde)\s+(?:pleine\s+et\s+entière\s+)?décharge\b[^.;]{0,80}?liquidat|"
                               r"(?:lui|leur)\s+donnent\s+décharge"),
    # someone is named (a title or a `:` list), not the statutes' rule (`Les directeurs sont nommés par le conseil`)
    ("appointment", r"(?:sont|est|ont\s+été|a\s+été)\s+nommée?s?\b[^.:;]{0,60}(?:administrat|commissaire|directeur|"
                    r"gérant|liquidat)\w*[^.;]{0,40}(?::|\b(?:MM?|Mme)\.?\s+[A-ZÀ-Ý])|(?:nomme|réélit|renomme|désigne)\s+"
                    r"(?:comme\s+|en\s+qualité\s+de\s+)?(?:administrat|commissaire|gérant|directeur|liquidat)\w*[^.;]{0,40}"
                    r"\b(?:MM?|Mme)\.?\s+[A-ZÀ-Ý]|"
                    # minutes: `Sont réélus à l'unanimité : 1° En qualité d'administrateur : M. X`
                    r"\b(?:sont|est)\s+(?:nommée?s?|réélue?s?|élue?s?|renommée?s?)\s+(?:à\s+l['’]unanimité\s*)?(?:des\s+voix\s*)?:|"
                    r"\b(?:MM?|Mme)\.?\s+[A-ZÀ-Ý][^.;]{0,80}\b(?:est|sont)\s+(?:nommée?s?|réélue?s?|élue?s?)\s+"
                    r"(?:administrat|commissaire)"),
    # an actual resignation, not the statutes' rule (`La démission d'un sociétaire est constatée …`)
    ("resignation", r"(?-i:[A-ZÀ-Ý][\wà-ÿ'’-]+),\s+[^.;]{0,80}?\bdémissionnaires?\b|(?:accepte\w*|prend\s+acte\s+de)\s+(?:la\s+|les\s+)?démissions?|(?:donne|donné|"
                    r"offre|offert|présente|présenté)e?s?\s+(?:sa|leur)\s+démission"),
    # `M. X a renoncé à la faculté de réméré lui accordée`, `renonce au bénéfice de …`
    ("renunciation", r"\b(?:a|ont|avoir)\s+renoncé|\brenonce(?:nt)?\s+(?:purement\s+et\s+simplement\s+)?(?:à\s+(?:la|sa|leur)|au)\s+"
                     r"(?:faculté|droit|bénéfice|action|privilège|hypothèque)|\b(?:doet|doen|heeft|hebben)\s+afstand\b"),
]
SECONDARY = [("apport", r"font\s+apport|fait\s+apport|apportent\s+à\s+la\s+société"),
             ("liquidator appointment", r"chargée?s?\s+de\s+(?:la\s+)?liquidation|nommée?s?\s+liquidat")]
CONDITIONAL = re.compile(r"(?i)\ben\s+cas\s+de\b|\bpourr?a\b|\bpourront\b|\bpeut\b|\bpeuvent\b|\bsera\b|\bseront\b|"
                         r"\bà\s+moins\s+que\b|\w+erait\b|\w+eraient\b|"
                         r"\bserait\b|\bdevra\b|\bdevront\b|\bs['’]il\b|\blorsque\b")
HEADER_ACTS = [("constitution", r"constitution"), ("dissolution", r"dissolution"), ("merger", r"fusion"),
               ("modification of statutes", r"modification|modificatif"), ("capital increase", r"augmentation\s+de\s+capital"),
               ("capital reduction", r"réduction\s+de\s+capital"), ("prorogation", r"prorogation|prolongation"),
               ("closure of liquidation", r"clôture|décharge"), ("resignation", r"démission"),
               ("appointment", r"\bnominations?\b"), ("transformation", r"transformation"), ("liquidation", r"liquidation"),
               ("partner withdrawal", r"retraite\s+d['’]associés?"), ("partner admission", r"admission\s+d['’]associés?")]
CLOSING_FORMULA = re.compile(r"(?i)dont\s+acte|fait\s+et\s+passé|ainsi\s+fait|fait\s+(?:(?:en\s+)?(?:double|triple|quadruple)"
                             r"(?:\s+originaux?)?\s*,?\s*|en\s+[^,.;\n]{1,60}?\s*,?\s*)?"
                             r"à\s+(?-i:[A-ZÀ-Ý])|waarvan\s+akte|gedaan\s+(?:en\s+(?:verleden|gepasseerd)\s+)?te\s+(?-i:[A-ZÀ-Ý])")
# an extract: `Par contrat passé devant Me Revelard, notaire à Gosselies, sous la date du 13 mai 1880`
# the opening of an extract of a notarial act (`Par contrat passé devant Me X, notaire à Y, sous la date du …`,
# `Suivant acte avenu devant Me de Leau, notaire à Ensival, le …`, Dutch `Uit eene aktie verleden voor meester X,
# notaris, residerende te Y, in date …`); at the start of the deed, not a cited act (`constituée par acte avenu …`)
EXTRACT = re.compile(r"(?i)(?:(?:par|suivant|d['’]un|aux\s+termes\s+d['’]un|il\s+(?:résult(?:e|at)|appert)\s+d['’]un)\s+(?:acte|contrat|"
                     r"expédition)\s+(?:authentique\s+)?(?:passé\s+|reçu\s+|avenu\s+|fait\s+)?"
                     # `D'un acte reçu par Me X`, `… du ministère de Me X`
                     r"(?:(?:par-?\s?)?devant|par|du\s+ministère\s+de)\s+(?:M\s*[ec]?\.?|Maître)\s*[^,]{2,60},\s*no[tl]?['’]?aire\s+(?:à|de\s+résidence\s+à|résidant\s+à|"
                     r"à\s+la\s+résidence\s+de)\s+([^,]{2,40}),?\s*"
                     r"(?:sous\s+la\s+date\s+du|en\s+date\s+du|le)\s+|"
                     r"uit\s+(?:eene?\s+)?(?:aktie|akte)\s+(?:verleden|gepasseerd)\s+voor\s+(?:meester|Mr\.?|M\.)\s*[^,]{2,80},\s*"
                     r"notaris\s*,?\s*(?:residerende|ter\s+standplaats|ter\s+residentie)?\s*(?:te|van)\s+([^,]{2,40}),?\s*"
                     r"(?:in\s+date|ter\s+datum\s+van|op|den)\s+)")
# the deed's own registration opens a paragraph (`Enregistré à Louvain le …`, `N° 516. — Enregistré …`); a cited act's
# registration is inline (`… sous seing privé, enregistré à Bruxelles …`)
OWN_REGISTRATION = re.compile(r"(?:^|\n)[ \t]*(?:N[°º]\s*\d+\s*\.?\s*[—–-]\s*)?(?=Enregistr|Geregistreerd)")
PLACE = re.compile(r"\b(?:à|te)\s+([A-ZÀ-Ý][\wà-ÿ'’-]+(?:[\s-][A-ZÀ-Ý][\wà-ÿ'’-]+)*)")
REGISTERED = re.compile(r"(?i)\benregistré\b|\bgeregistreerd\b")
REFERENCE = re.compile(r"(?i)vol(?:ume)?\.?\s*\d+[^.]*?(?:case|c\.)\s*\d+|vol(?:ume)?\.?\s*\d+,\s*fol(?:io)?\.?\s*\d+\w*|"
                       r"boek\s*\d+[^.]*?vak\s*\d+")  # Dutch: `boek 130, blad 77 verso, vak 1`
REG_PLACE = re.compile(r"\b(?:à|te)\s+([A-ZÀ-Ý][\wà-ÿ'’-]+(?:[\s-][A-ZÀ-Ý][\wà-ÿ'’-]+)*(?:\s*\([A-ZÀ-Ý][^)]{1,30}\))?)")
AMOUNT_FR = AMOUNT  # a sum in any currency (conventions.CURRENCIES), the name kept for its users
# `Reçu 2 fr. 40 c.`, `aux droits de 6 fr. 60 c.`, `Reçu pour société 7 francs, et à titre de marché 147 francs`
FEE = re.compile(rf"(?i)(?:reçu|récu|aux\s+droits\s+de)\b,?\s*([^.]{{0,60}}?{AMOUNT_FR}(?:[^.]{{0,60}}?{AMOUNT_FR})?)")
RECEVEUR = re.compile(r"(?i)(?:le\s+receveur(?:\s+intérimaire|\s+p\.\s*i\.)?,?\s*\(?\s*sign[ée]\s*\)?,?\s*|\bpar\s+(?:M\.|Mr\.?|monsieur)\s*|"
                      r"de\s+ontvanger,?\s*\(?\s*(?:geteekend|get\.)\s*\)?,?\s*|\bdoor\s+(?:den\s+heer|M\.|Mr\.?)\s*)"
                      r"(?-i:((?:[A-ZÀ-Ý]\.\s*)*[A-ZÀ-Ý][\wà-ÿ'’-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’-]+){0,2}))")
DEPOSIT = re.compile(r"(?i)déposée?\s+au\s+greffe\s+du\s+(tribunal[^,()]*?\b(?:de|d['’]|du)\s*(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)|"
                     r"neergelegd\s+ter\s+griffie\s+(?:der|van\s+de)\s+(rechtbank[^,()]*?\b(?:te|van)\s+(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)")
CITED = re.compile(r"(?i)\b(constituée?|modifiée?|prorogée?|dissoute|transformée?|passée?|reçue?)\b,?\s+(?:par\s+)?acte\b")
# a contract cited by its subject: `suivant contrat de cession d'actions de sucrerie, avenu devant le notaire soussigné,
# le 1er août 1878`, `par acte de vente passé devant Me X`
CITED_CONTRACT = re.compile(r"(?i)\b(?:(?:suivant|par|d['’]un|aux\s+termes\s+d['’]un)\s+(?:contrat|acte|convention)\s+"
                            r"(?:de|d['’])\s*(?P<subject>[a-zà-ÿ'’ -]{3,60}?)\s*,?\s+|"
                            # `qui a existé entre eux …, en vertu d'un contrat reçu par Me Renoz, notaire à Liège, le …`
                            r"en\s+vertu\s+d['’]un\s+(?:contrat|acte|convention)\s+)(?:avenu|passé|reçu|fait)e?\s+"
                            r"(?:devant|par|sous\s+seing)")


def number(words: str) -> int | None:
    """ A French number in words or digits (`vingt-quatre`, `mil huit cent quatre-vingt`, `dix-neuf cent neuf`). """
    words = words.strip().lower()
    if re.fullmatch(r"\d+", words):
        return int(words)
    big, total, current, seen = 0, 0, 0, False
    for w in (x.strip(".,;:") for x in re.split(r"[\s-]+", words)):
        if w in ("et", "le", "l'an", "", "en", "den", "het"):
            continue
        if w not in UNITS and DUTCH_ORDINAL.sub("", w) in UNITS:
            w = DUTCH_ORDINAL.sub("", w)
        if w in ("million", "millions", "milliard", "milliards"):  # `deux millions cinq cent mille` (sums)
            big += (total + current or 1) * (10 ** 9 if w.startswith("milliard") else 10 ** 6)
            total, current, seen = 0, 0, True
        elif w in ("mil", "mille", "duizend"):
            total += (current or 1) * 1000
            current, seen = 0, True
        elif w in ("cent", "cents", "honderd"):
            current, seen = (current or 1) * 100, True
        elif w in ("vingt", "vingts") and current % 100 == 4:
            current, seen = current - 4 + 80, True  # quatre-vingt
        elif w in UNITS:
            current, seen = current + UNITS[w], True
        else:
            return None
    return big + total + current if seen else None


DATE = re.compile(rf"(?i)(?:\b(\d{{1,2}})(?:er|e|ste|sten|de|th|['’]?en)?|\b({NUMBER_WORDS}?))\s+(?:du\s+mois\s+de\s+|de\s+)?({MONTH})\b"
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
        words = re.sub(r"(?i)\s+(?:du\s+mois\s+de|de)\s*$", "", m.group(2) or "")  # the words took `du mois de`
        day = int(m.group(1)) if m.group(1) else trailing_number(re.split(r"(?i)\b(?:le|ce)\b", words)[-1])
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


ABBREVIATED = re.compile(r"(?:\b(?:[A-ZÀ-Ý]|[A-ZÀ-Ý][a-zà-ÿ]{1,2}|MM|Mme|Mlle|Me|Mc|Dr|St|Ste|Cie|C°|n°|no|art|Art|fr|c|vol|"
                         r"fol|av|bd|ch|Vve|etc)|\d)$")


def sentences(text: str, start: int, end: int):
    """ (start, end) of the sentences of text[start:end] (at `.`, `;`, `:` or a blank line; not after an initial or an
        abbreviation: `MM. Emile Delhaire et Ch. Bivort sont nommés …` is one sentence). """
    pos = start
    for m in re.finditer(r"[.;:](?=\s)|\n\n", text[start:end]):
        cut = start + m.start()
        if m.group(0) == "." and ABBREVIATED.search(text[max(start, cut - 5):cut]):
            continue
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
                if m and not CONDITIONAL.search(text[a:a + m.end()]):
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
APPEARED = re.compile(r"(?i)\b(?:a|ont|est|sont)\s+compar(?:u|us|a)\s*[:：]?")
MANDATARY = re.compile(r"(?i)(?:constitu\w*\s+(?:pour\s+)?(?:son|sa|ses|leur|leurs)?\s*mandataires?\b|donne\w*\s+(?:par\s+les\s+"
                       r"présentes\s+)?(?:procuration|pouvoir)\s+à\b)[^.;]{0,120}?(?=\b(?:MM?|Mme)\.?\s|\b(?-i:[A-ZÀ-Ý]))")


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
        window = re.split(r"(?i)\benregistr", window)[0]  # the registration's date is never the deed's
        iso, date_text = parse_date(window)
        if iso:
            cut = window.find(date_text)
            place = PLACE.search(window[:cut] if cut > 0 else window[:120])
            return {"text": date_text, "iso": iso}, (place.group(1) if place else None), \
                (m.start(), m.start() + (cut + len(date_text) if cut >= 0 else 120))
    return None, None, None


def registration_after(text: str, start: int, end: int):
    """ (registration, span) of the first `Enregistré …` in text[start:end], with the receveur's line after it. """
    m = next((m for m in OWN_REGISTRATION.finditer(text, start, end)), None)
    if not m:
        return None, None
    m = REGISTERED.search(text, m.end())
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
            opening = a <= m["start"] < a + 700 and re.search(  # after a long title / an opening date
                r"(?i)(?:par-?\s?devant|pardevant|devant|voor)\s+(?:nous,?\s+)?(?:M\s*['’]?[ec]?\.?|Maître|meester|Mr\.?)?\s*$",
                text[max(0, m["start"] - 40):m["start"]])
            if a <= m["start"] < a + 200 or opening or expedition and re.search(r"(?i)pour\s+expédition\s*:?\s*$",
                                                                                text[max(0, m["start"] - 25):m["start"]]):
                return p["id"]
    return None


def mandataries(text: str, start: int, end: int, persons: list[dict]) -> list:
    """ The persons named after `constitue pour ses mandataires …` up to the next `:` / sentence end (`MM. Théodore
        Fressont, entrepreneur, …, et Hector Denis, avocat, …`). """
    stop_at = start + min(400, end - start)
    for m in re.finditer(r":|\n\n|\.(?=\s+[A-ZÀ-Ý][a-zà-ÿ])", text[start:stop_at]):
        if m.group(0) == "." and ABBREVIATED.search(text[max(0, start + m.start() - 5):start + m.start()]):
            continue  # `M. Auguste Hooreman`
        stop_at = start + m.start()
        break
    found = sorted({(m["start"], p["id"]) for p in persons for m in p.get("mentions", []) if start <= m["start"] < stop_at})
    return list(dict.fromkeys(pid for _, pid in found))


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
              "mandataries": mandataries(text, mand.end(), b, persons) if mand else [],
              "witnesses": [p["id"] for p in persons if "witness" in p.get("roles", []) and in_section(p)],
              "registration": reg, "legalisation": leg}
    if reg and reg.get("receveur"):
        reg["receveur_id"] = actor_id(persons, reg["receveur"])
    if leg and leg.get("by"):
        leg["by_id"] = actor_id(persons, leg["by"])
    spans = [x for x in (span, reg_span, leg_span) if x] + \
        ([(appeared.start(), appeared.end())] if appeared else []) + ([(mand.start(), mand.end())] if mand else [])
    return record, spans


BODY = (r"assemblée\s+générale(?:\s+(?:extraordinaire|ordinaire|spéciale|annuelle))?(?:\s+des\s+(?:actionnaires|associés|"
        r"sociétaires|obligataires|porteurs\s+de\s+parts)(?:\s+et\s+des\s+\w+)?)?|conseil\s+d['’]administration|"
        r"conseil\s+général|conseil\s+de\s+surveillance|collège\s+des\s+commissaires")
# the body that met / decided in this deed (minutes of a meeting), not a rule of the statutes
MEETING = re.compile(rf"(?i)(?:(?:la\s+présente|l['’]|cette)\s*({BODY})\b"
                     rf"((?:(?!\bqui\b|\bnotamment\b|\bcompétence\b|\bdroit\b|à\s+l['’]effet|\bpour\b)[^.;]){{0,100}}?)"
                     rf"\b(?:s['’]est\s+réunie|est\s+réunie|réunie|a\s+décidé|décide|a\s+nommé|nomme|a\s+résolu|résout|"
                     rf"a\s+approuvé|approuve|s['’]est\s+tenue|tenue)\b"
                     rf"|(?:s['’]est\s+réunie|se\s+sont\s+réunis|réunis)\s*,?\s+(?:en\s+)?(?:l['’])?({BODY})"
                     # minutes: `Extrait du procès-verbal de l'assemblée générale ordinaire du 28 avril 1880`
                     rf"|procès-verbal\s+de\s+(?:la\s+séance\s+de\s+)?l['’]({BODY}))")
CHAIR = re.compile(r"(?i)sous\s+la\s+présidence\s+de\s+(?:M|Mme|MM)\.?\s*|(?:est\s+)?présidée?\s+par\s+(?:M|Mme)\.?\s*|"
                   r"onder\s+(?:het\s+)?voorzitterschap\s+van\s+(?:den\s+heer\s+|M\.?\s*|Mr\.?\s*)?|"
                   r"voorgezeten\s+door\s+(?:den\s+heer\s+|M\.?\s*|Mr\.?\s*)?")
# the meeting's officers: who they are follows the cue (`Sont nommés scrutateurs MM. Bozet et Alphonse Poncelet`,
# `secrétaire : M. X`, `désigne comme secrétaire M. X`) or precedes it in the sentence (`MM. A et B remplissent les
# fonctions de scrutateurs`, `M. X est désigné comme secrétaire`)
OFFICER_WORD = {"scrutineers": r"scrutateurs?|stemopnemers?", "secretary": r"secrétaire|secretaris"}
# after a verb (`Sont nommés scrutateurs MM. …`, `désigne comme secrétaire M. …`) or a colon (`Scrutateurs : MM. …`)
# (`Remplissent les fonctions de scrutateurs, MM. …`, `appelle aux fonctions de secrétaire de l'assemblée M. …`)
OFFICER_AFTER = r"(?:(?:(?:sont|est)\s+(?:nommée?s?|désignée?s?|appelée?s?|choisie?s?)|(?:nomme|désigne|choisit|appelle)|" \
                r"(?:remplissent|remplit)\s+les|(?:worden|wordt)\s+(?:benoemd|aangeduid|aangesteld)\s+(?:tot|als))\s*(?:comme\s+|pour\s+|" \
                r"en\s+qualité\s+de\s+|(?:aux\s+)?fonctions\s+de\s+)?(?:{w})(?:\s+de\s+(?:l['’]assemblée|la\s+séance|" \
                r"la\s+réunion))?\s*[:,]?|(?:{w})\s*:)\s*(?:MM?\.|Mme|M\^\{{me\}}|messieurs|monsieur|de\s+heeren|den\s+heer)?\s*"
OFFICER_BEFORE = r"(?:remplissent|remplit|acceptent|accepte|exercent|exerce|faisant)\s+(?:les\s+)?fonctions?\s+de\s+(?:{w})|" \
                 r"(?:sont|est)\s+(?:nommée?s?|désignée?s?|appelée?s?|choisie?s?)\s+(?:comme\s+|pour\s+|en\s+qualité\s+de\s+)?(?:{w})"


def officers(text: str, a: int, b: int, persons: list[dict]) -> dict:
    """ {scrutineers: [ids], secretary: id} of the meeting whose minutes are text[a:b]. """
    starts = sorted((m["start"], m["end"], p["id"]) for p in persons for m in p.get("mentions", []) if a <= m["start"] < b)
    out = {}
    for field, word in OFFICER_WORD.items():
        found = []
        for m in re.finditer(r"(?i)" + OFFICER_BEFORE.format(w=word), text[a:b]):
            x = max([a] + [a + k.end() for k in re.finditer(r"[.;]\s|\n\n|:\s", text[a:a + m.start()])])
            found = [pid for start, end, pid in starts if x <= start < a + m.start()]
            if found:
                break
        for m in [] if found else re.finditer(r"(?i)" + OFFICER_AFTER.format(w=word), text[a:b]):
            pos = a + m.end()
            for start, end, pid in starts:  # the list after the cue: `MM. A et B`, `M. A, M. B et M. C`
                if start < pos:
                    continue
                if not re.fullmatch(r"(?i)\s*(?:,|et|en)?\s*(?:et\s+)?(?:(?:MM?|Mme|Mlle)\.?\s*)?", text[pos:start]):
                    break
                found.append(pid)
                pos = end
            if found:
                break
        if found:
            out[field] = list(dict.fromkeys(found)) if field == "scrutineers" else found[0]
    return out
SECURITY_WORD = r"(?:actions?|obligations?|parts?\s+(?:sociales|de\s+fondateur|bénéficiaires)|parts?)"
QUANTITY = (rf"\d[\d.,  ]*\s+{SECURITY_WORD}(?:\s+(?!de\b|du\b|à\b|qu|ont\b|été\b|sont\b|seront\b|et\b|ayant\b|"
            rf"qui\b|en\b|pour\b|par\b|souscrit)[a-zàéèêç]+){{0,3}}")
ALLOCATION = [("apport", re.compile(rf"(?i)(?:recevront|reçoivent|sont\s+attribuées?|est\s+attribué|en\s+rémunération[^.;]{{0,80}}?)"
                                   rf"\s*,?\s*({QUANTITY})")),
              ("subscription", re.compile(rf"(?i)({QUANTITY})[^.;:]{{0,40}}?\b(?:ont\s+été\s+|sont\s+)?souscrit(?:e|es|s)?\b"))]
ISSUE = re.compile(rf"(?i)(?:création|émission|crée|émet|émettre|porté\s+à[^.;]{{0,60}}?par\s+la\s+création\s+de)\s+(?:de\s+)?"
                   rf"({QUANTITY})(?:\s+(?:nouvelles?\s+)?de\s+({AMOUNT}))?")


PAID_UP = re.compile(rf"(?i)(?:premier\s+)?versement\s+(?:immédiat\s+)?de\s+(\d+\s*(?:p\.\s*c\.|%|pour\s*cent))"
                     rf"(?:[^.;]{{0,120}}?\bsoit\s+(?:ensemble\s+|au\s+total\s+)?({AMOUNT}))?")


def meetings(text: str, a: int, b: int, persons: list[dict], skip: tuple[int, int] | None = None):
    """ ([meetings], spans) of the bodies that met or decided in text[a:b] (minutes may hold several: an ordinary and
        an extraordinary general meeting), one per body and date — `L'assemblée générale … réunie le 22 mai 1909,
        a nommé`, `la présente assemblée générale est réunie …`, `L'assemblée générale décide la fusion` — in a
        non-conditional sentence; with its kind, date, place and chair (`sous la présidence de M. X`). """
    out, spans = [], []
    for x, y in sentences(text, a, b):
        if skip and skip[0] <= x < skip[1]:
            continue  # the statutes' rules (`… ratification par les actionnaires réunis en assemblée générale`)
        sentence = text[x:y]
        m = MEETING.search(sentence)
        if not m or CONDITIONAL.search(sentence) or re.search(r"(?i)\bchaque\s+année\b|\bannuellement\b|\btous\s+les\s+ans\b", sentence):
            continue  # a rule of the statutes (`L'assemblée générale … est tenue chaque année à Liège`)
        body = (m.group(1) or m.group(3) or m.group(4)).strip()
        iso, date_text = parse_date(sentence[m.start():m.end() + 80])  # `réunie le 22 mai 1909`, `tenue cejourd'hui`
        chair = CHAIR.search(text, x, min(b, y + 400))
        chair_id = mention_after(persons, chair.end(), 20) if chair else None
        place = re.search(r"\bà\s+([A-ZÀ-Ý][\wà-ÿ'’-]+)", sentence[m.end():])
        item = {"body": body, "_at": x, "date": {"iso": iso, "text": date_text} if iso else None,
                "place": place.group(1) if place else None, "chair": chair_id,
                **officers(text, x, min(b, y + 600), persons)}
        same_body = lambda x, y: x.lower().startswith(y.lower()) or y.lower().startswith(x.lower())
        known = next((o for o in out if same_body(o["body"], body)
                      and (not item["date"] or not o["date"] or o["date"]["iso"] == iso)), None)
        if known is None:
            out.append(item)
        else:  # the same meeting again: complete it (the longer name of the body)
            known.update({k: v for k, v in item.items() if v and not known.get(k)})
            if len(body) > len(known["body"]):
                known["body"] = body
        spans.append((x, y))
    return out, spans


def securities(text: str, a: int, b: int, company: dict, persons: list[dict]):
    """ ([securities], spans): what the deed creates or changes — the capital structure of a founding (`2,500
        actions de 500 francs`) with its allocation (`les comparants sub n°1 recevront 2,052 actions entièrement
        libérées` -> the contributors; `448 actions restantes ont été souscrites comme suit` -> the subscribers), and
        new securities of an issue or capital increase; operative sentences only. """
    out, spans = [], []
    count = (company.get("share_count") or {}).get("text") if isinstance(company.get("share_count"), dict) else None
    if count and not (re.match(r"\d", count) or leading_number(count)[0]):
        count = None  # not a number of securities (`le cinquième au moins`)
    if count:
        noun = re.search(SECURITY_WORD, count, re.I)
        item = {"security": noun.group(0) if noun else count, "count": re.match(r"[\d.,  ]+", count).group(0).strip()
                if re.match(r"\d", count) else count,
                "nominal_value": (company.get("share_value") or {}).get("text") if isinstance(company.get("share_value"), dict) else None,
                "allocation": []}
        contributors = [p["id"] for p in persons if "contributor" in p.get("roles", [])]
        for x, y in sentences(text, a, b):
            sentence = text[x:y]
            if CONDITIONAL.search(sentence):
                continue
            for kind, pattern in ALLOCATION:
                m = pattern.search(sentence)
                if m:
                    to = contributors if kind == "apport" else "subscribers"
                    alloc = {"for": kind, "count": m.group(1).strip(), "to": to}
                    if re.search(r"(?i)entièrement\s+libérée?s|intégralement\s+libérée?s", m.group(1) + sentence[m.end():m.end() + 30]):
                        alloc["paid_up"] = {"share": "100 p. c."}
                    elif kind == "subscription":  # `un premier versement de 10 p. c. …, soit ensemble 22,400 francs`
                        paid = PAID_UP.search(text, x, min(b, y + 1500))
                        if paid:
                            alloc["paid_up"] = {"share": re.sub(r"\s+", " ", paid.group(1)),
                                                "total": split_amount(paid.group(2)) if paid.group(2) else None}
                            spans.append(paid.span())
                    item["allocation"].append(alloc)
                    spans.append((x + m.start(1), x + m.end(1)))
        out.append(item)
    for x, y in sentences(text, a, b):
        sentence = text[x:y]
        m = ISSUE.search(sentence)
        if m and not CONDITIONAL.search(sentence):
            noun = re.search(SECURITY_WORD, m.group(1), re.I)
            out.append({"security": noun.group(0) if noun else m.group(1), "count": m.group(1).strip(),
                        "nominal_value": m.group(2), "issued": True})
            spans.append((x + m.start(), x + m.end()))
    return out, spans


TITLE_ACT = re.compile(r"(?i)^(?:modifications?|dissolution|constitution|prorogation|fusion|transformation|liquidation|"
                       r"nominations?|augmentation\s+de\s+capital|réduction\s+de\s+capital|statuts)\s+(?:aux\s+statuts\s+)?"
                       r"(?:à|de|des|du)\s+(?:la\s+)?")
LEGAL_FORM_TITLE = re.compile(r"(?i)^(société\s+(?:anonyme|en\s+nom\s+collectif|en\s+commandite(?:\s+(?:simple|par\s+actions))?|"
                              r"coopérative)|association\s+(?:en\s+participation|momentanée)|"
                              r"(?:vennootschap|maatschappij|associatie)\s+in\s+(?:samen\w*|gezamen\w*|gemeene?n?)\s+naam|"
                              r"vennootschap\s+onder\s+firma|"
                              r"naamlooze\s+(?:vennootschap|maatschappij)|(?:gewone\s+)?commanditaire\s+vennootschap|"
                              r"vennootschap\s+bij\s+wijze\s+van\s+geldschieting|samenwerkende\s+(?:vennootschap|maatschappij))")


def title_company(title: str | None) -> dict:
    """ The company a Moniteur title names: {name, legal_form, seats, object}. The title's grammar: an optional act
        (`Modifications à la`), the legal form, `:` or `sous la raison sociale :` before the firm name, `, établie à
        <seat> [et à <seat>]`, further acts after ` — `. A société anonyme without `:` is named by the whole title
        (`Société anonyme des ateliers de construction de Malines.`); a title that only names an act (`Dissolution de
        Société.`) names no company. """
    if not title:
        return {}
    main = re.sub(r"-\s+(?=[a-zà-ÿ]['’])", "-", title.split(" — ")[0]).strip(" .")  # `Fontaine- l'Evêque`
    rest = TITLE_ACT.sub("", main)
    form = LEGAL_FORM_TITLE.match(rest)
    seat = re.search(r",\s*(?:établie?|ayant\s+son\s+siège)\s+à\s+(.+)$", rest) or \
        re.search(r",\s*(?:gevestigd\s+)?(?:à|te)\s+((?-i:[A-ZÀ-Ý])[^,:]*(?:,\s*(?-i:[A-ZÀ-Ý])[^,:]*)?)$", rest)
    head = rest[:seat.start()] if seat else rest
    out = {"legal_form": form.group(1) if form else None,
           "seats": [x.strip(" .") for x in re.split(r"\s+et\s+(?:à\s+)?|,\s*", seat.group(1))] if seat else []}
    if ":" in head:
        name = head.rsplit(":", 1)[1].strip(" .«»\"")
        purpose = re.search(r"(?i)\bpour\s+(.+?)\s+(?:sous\s+la\s+(?:raison|dénomination)|:)", head)
        after = re.search(r"(?i),\s*pour\s+(.+)$", name)  # `Florence Delhaise et sœur, pour l'exploitation de …`
        if after:
            name = name[:after.start()].strip()
        out["name"] = name
        out["object"] = purpose.group(1) if purpose else (after.group(1).strip(" .") if after else None)
    elif form and re.match(r"(?i)société\s+anonyme|société\s+coopérative", form.group(1)) and len(head) > len(form.group(1)) + 3:
        out["name"] = head.strip()
    return {k: v for k, v in out.items() if v}


def header_acts(header: str | None) -> list[str]:
    """ The acts a Moniteur header names, in their order (`Modifications à la Société … — Retraite d'associé.` ->
        modification of statutes, partner withdrawal); [] for a header that only names the company. """
    found = [(m.start(), act) for act, pattern in HEADER_ACTS for m in [re.search(rf"(?i){pattern}", header or "")] if m]
    return [act for _, act in sorted(found)]


# the notary formula opens the deed, possibly after its date (`L'an mil huit cent quatre-vingts, le douze janvier,
# par-devant nous`); Dutch `Voor Mr Karel de Brouckere, notaris`
NOTARY_OPENING = re.compile(r"(?i)[\s.—–-]*(?:(?:l['’]an|le|aujourd['’]hui|heden|op\s+den|den)\b[^.;]{3,120}?,\s*)?"
                            r"(?:(?:par-?\s?devant|pardevant|devant)\s+(?:nous|M\s*[ec]?\.?|Maître)|voor\s+(?:ons|Mr\.?|"
                            r"meester|M\.)\s)")
# a private act's own date in an extract: `acte fait double sous seing privé, le 31 décembre 1879`, `Extrait d'acte
# d'association en date du 14 janvier 1880`, `contrat de société du …`
PRIVATE_ACT = re.compile(r"(?i)\b(?:acte|contrat|convention|écrit)\s+(?:d['’]association\s+|de\s+société\s+)?"
                         r"(?:fait\s+(?:double|triple|en\s+\w+(?:\s+originaux)?)\s*,?\s*)?(?:sous\s+seing\s+privé\s*,?\s*)?"
                         r"(?:fait\s+(?:double|triple)\s*,?\s*)?(?:en\s+date\s+du|daté\s+du|du|le|(?:passé\s+)?à\s+(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+"
                         r"\s*,?\s*(?:le|en\s+date\s+du))\s+(?=\S)")
# a deed that opens with its date: `Le 1er janvier 1880, il a été formé …`, `L'an mil huit cent quatre-vingts, le …`
OPENING_DATE = re.compile(r"(?i)\s*(?:l['’]an\s+[^,.;]{4,80},\s*le\b|le\s+(?:\d{1,2}(?:er)?|[a-zé]+(?:-[a-zé]+)*)\s+(?:du\s+mois\s+de\s+)?"
                          + MONTH + r"|aujourd['’]hui\b|heden\b|op\s+den\b|den\s+\w+\s+" + MONTH + r")")
# the opening of an extract that reproduces an act (not a cited act: `constituée par acte du …`)
# (`par`, `suivant` only opening a sentence: `La société constituée par acte en date du …` cites an act)
EXTRACT_OPENING = re.compile(r"(?i)(?:^|(?:^|[.:;\n—–]\s*)(?:par|suivant|aux\s+termes\s+d['’]un)|\b(?:d['’]un|"
                             r"il\s+(?:résulte|appert)\s+d['’]un|extrait\s+d['’]un?|extrait\s+de\s+l['’]))\s*$")
# a private deed signed with place and date on a line of its own: `Bruxelles, le 14 janvier 1880.`, `Fait et signé à
# Battice, le quinze juin 1909.`; the date closes the line
DATED_LINE = re.compile(r"(?:^|\n)[ \t]*(?:(?:Fait|Donné|Acte\s+dressé|Signé)(?:\s+et\s+signé)?\s+à\s+)?(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+"
                        r"(?:[ -](?:(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+|lez|lès|sur|sous|en|le|la))*,\s*(?:le|ce|den)\s+", re.M)


def own_date(text: str, a: int, b: int, header: str | None, lines: bool = False):
    """ ({text, iso}, span) of a deed without a closing formula: the private act an extract reproduces (opening the
        deed, its date right after: `Par acte sous seing privé, en date du …`), the date the deed opens with; with
        lines, a signed `<Place>, le <date>.` line (after the meetings' dates: an extract of minutes is dated by its
        meeting). """
    start = a + len(header) if header and text[a:a + len(header)] == header else a
    body = text[start:b].lstrip(" \n.—–-")
    at = b - len(body) if body else start
    if not lines:
        m = PRIVATE_ACT.search(text, at, min(b, at + 400))
        # the window opens with a line break at the body start, so `^` is a real sentence start
        window = ("\n" if m and m.start() - 60 <= at else "") + text[max(at, m.start() - 60):m.start()] if m else ""
        if m and EXTRACT_OPENING.search(window) or m and m.start() - at <= 3:
            iso, date_text = parse_date(text[m.end():m.end() + 80])
            if iso and text[m.end():m.end() + 80].find(date_text) <= 3:
                return {"text": date_text, "iso": iso}, (m.start(), m.end() + len(date_text))
        if OPENING_DATE.match(body):
            iso, date_text = parse_date(body[:250])
            if iso and body.find(date_text) <= 3:
                return {"text": date_text, "iso": iso}, (at, at + len(date_text))
        return None, None
    for m in DATED_LINE.finditer(text, start, b):
        end = text.find("\n", m.end())
        line = text[m.end():end if 0 <= end < b else b]
        iso, date_text = parse_date(line)
        if iso and line.find(date_text) <= 12 and not line[line.find(date_text) + len(date_text):].strip(" .") and \
                not re.search(r"(?i)enregistr|déposé|geregistreerd", text[max(a, m.start() - 5):m.end()]):
            return {"text": date_text, "iso": iso}, (m.start(), m.end() + len(line))
    return None, None


# a published balance sheet: the deed opens with it (`Bilan arrêté au 30 juin 1879.`, `Bilan au 31 décembre 1878.`)
BALANCE_SHEET = re.compile(r"(?i)\s*(?:bilan|compte\s+de\s+profits\s+et\s+pertes|situation\s+(?:active\s+et\s+passive|au)|"
                           r"balans|inventaire\s+(?:arrêté\s+)?au)\b")
# an extract of an arbitral award, published like a deed: `Par sentence arbitrale en date du 19 janvier 1880, …`
AWARD = re.compile(r"(?i)\bsentence\s+arbitrale|\bjugement\s+arbitral|\bscheidsrechterlijke?\s+(?:uitspraak|vonnis)")


def deed_record(text: str, secs: list[dict], header: str | None, deed_number: str | None, persons: list[dict],
                company: dict) -> dict:
    """ The deed's own record (see the module docstring); `notary` is the id of the notary's person record;
        `consumed`: the text spans the record was read from (their NER entities are not leftovers). """
    deed_spans = [(s["start"], s["end"]) for s in secs if s["label"] == "deed"]
    a, b = deed_spans[0] if deed_spans else (0, len(text))
    record = {"deed_number": deed_number, "header": header, "act_type": None, "secondary_acts": [], "form": None,
              "document": None, "date": None, "place": None, "notary": None, "registration": None, "deposit": None, "cited_acts": [],
              "annexes": []}
    consumed: list[tuple[int, int]] = []

    found = operative(text, [(a, b)], ACTS)
    titled = header_acts(header)
    record["act_type"] = titled[0] if titled else (found[0][0] if found else None)
    more = operative(text, [(a, b)], SECONDARY)
    record["secondary_acts"] = list(dict.fromkeys(act for act in titled[1:] + [x for x, *_ in found + more]
                                                  if act != record["act_type"]))
    consumed += [(x, y) for _, x, y in found + more]

    deed_text = text[a:b]
    # notarial: the deed opens with the notary formula (`Par-devant Me X`), or is an extract of a notarial act (`Par
    # contrat passé devant Me X, notaire à Y, sous la date du …`); minutes: an extract of a meeting's minutes;
    # private otherwise (`Entre les soussignés`, `Fait en double à …`)
    opening = deed_text[len(header or ""):][:400] if header and deed_text.startswith(header or "") else deed_text[:400]
    extract = EXTRACT.search(deed_text[:1500])
    body_at = len(header) if header and deed_text.startswith(header) else 0
    if extract and (extract.start() - body_at > 300 or
                    re.search(r"(?i)(?:constituée?|formée?|modifiée?|établie?|prorogée?|dissoute?)\s*,?\s*$|\ben\s+vertu\s*$",
                              deed_text[max(0, extract.start() - 40):extract.start()])):
        extract = None  # a cited act (`…, constituée par acte avenu devant Me Biar, … le 25 mai 1877`)
    if NOTARY_OPENING.match(opening) or extract:
        record["form"], record["document"] = "public", ("extract" if extract else "deed")
    elif re.search(r"(?i)procès-verbal", opening):
        record["form"], record["document"] = "private", "minutes"
    else:
        record["form"], record["document"] = "private", "deed"
    if AWARD.search(deed_text[body_at:body_at + 600]):  # `Par sentence arbitrale en date du …`: an arbitral award
        record["form"], record["document"] = "private", "award"
    if BALANCE_SHEET.match(deed_text[body_at:body_at + 300]):  # `Bilan arrêté au 30 juin 1879.`: the tables are not
        record["form"], record["document"] = "private", "balance sheet"  # in the text; another pipeline reads them

    record["date"], record["place"], span = closing_date(text, a, b)
    if record["date"] is None and extract:  # an extract: the date of the act it reproduces
        iso, date_text = parse_date(text[a + extract.end() - 25:a + extract.end() + 60])
        if iso:
            record["date"], record["place"] = {"text": date_text, "iso": iso}, None
            consumed.append((a + extract.start(), a + extract.end() + 30))
    record["inventory_span"] = (span[1], b) if span else None  # after the closing formula: signatures, inventories
    if span:
        consumed.append(span)
    consumed += [m.span() for m in PROCURATION_REF.finditer(text, a, b)]
    if record["date"] is None:  # a private act, a deed that opens with its date, a `<Place>, le <date>.` line
        record["date"], own = own_date(text, a, b, header)
        if own:
            consumed.append(own)
    if record["date"] is None and header:  # fallback: the header's date
        iso, date_text = parse_date(header)
        if iso:
            record["date"] = {"text": date_text, "iso": iso}

    record["registration"], span = registration_after(text, span[0] if span else a, b)
    if span:
        consumed.append(span)
        if record["registration"].get("receveur"):
            record["registration"]["receveur_id"] = actor_id(persons, record["registration"]["receveur"])

    dep = DEPOSIT.search(text)
    if dep:
        window = text[dep.start():dep.start() + 250].split(")")[0]
        iso, _ = parse_date(window)
        record["deposit"] = {"text": window.strip(" ("), "court": dep.group(1) or dep.group(2), "date": iso}
        consumed.append((dep.start(), dep.start() + len(window)))

    record["notary"] = notary_of(persons, text, a)
    art1 = re.search(r"(?i)\bart(?:icle)?\.?\s*1(?:er)?\b[.\s]", text[a:b])
    art_end = CLOSING_FORMULA.search(text, a + art1.end(), b) if art1 else None
    record["meetings"], spans = meetings(text, a, b, persons,
                                         (a + art1.start(), art_end.start() if art_end else b) if art1 else None)
    consumed += spans
    if record["date"] is None and record["meetings"] and record["meetings"][0].get("date"):
        record["date"] = record["meetings"][0]["date"]  # minutes: the meeting's date
    if record["date"] is None:  # a private deed signed `<Place>, le <date>.`
        record["date"], own = own_date(text, a, b, header, lines=True)
        if own:
            consumed.append(own)
    # minutes of several meetings: each extract has its own registration (`… case 8` / `… case 7`)
    starts = [m.pop("_at") for m in record["meetings"]]  # in text order
    for k, m in enumerate(record["meetings"]):
        nxt = starts[k + 1] if k + 1 < len(starts) else b
        if record["document"] == "minutes":
            reg, span = registration_after(text, starts[k], nxt)
            if reg:
                if reg.get("receveur"):
                    reg["receveur_id"] = actor_id(persons, reg["receveur"])
                m["registration"] = reg
                consumed.append(span)
    if record["document"] == "minutes" and record["meetings"] and \
            all(m.get("registration") for m in record["meetings"]):
        record["registration"] = None  # it is the first meeting's (no duplicate)
    record["securities"], spans = securities(text, a, b, company, persons)
    consumed += spans

    last_notary = None
    cites = sorted(list(CITED.finditer(text, a, b)) + list(CITED_CONTRACT.finditer(text, a, b)), key=lambda m: m.start())
    for m in cites:
        if m.re is CITED_CONTRACT and any(x.start() <= m.start() < x.start() + 220 for x in cites if x.re is CITED):
            continue
        window = text[m.start():m.start() + 220]
        stop = re.search(r"\bet\s+(?:constituée?|modifiée?|prorogée?|dissoute|transformée?)\b|;|\n\n", window[5:])
        window = window[:5 + stop.start()] if stop else window
        iso, date_text = parse_date(window)
        if not iso or (record["date"] and iso == record["date"]["iso"]):
            continue
        n = re.search(r"(?:M\s*e|Me|Mc|notaire)\s+([A-ZÀ-Ý][\wà-ÿ'’-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’-]+)*)", window)
        notary_name = n.group(1) if n else (last_notary if re.search(r"(?i)même\s+notaire", window) else None)
        if not notary_name and re.search(r"(?i)\bnotaire\s+soussigné", window) and record.get("notary") is not None:
            own = next((p for p in persons if p["id"] == record["notary"]), None)  # the deed's own notary
            notary_name = own and own.get("name")
        last_notary = notary_name or last_notary
        verb = m.group(1).lower() if m.re is CITED else "contract"
        act = ("constitution" if verb.startswith("constitu") else "modification" if verb.startswith("modifi") else
               "prorogation" if verb.startswith("prorog") else "dissolution" if verb.startswith("dissout") else
               "transformation" if verb.startswith("transform") else "contract" if verb == "contract" else "act")
        reg = re.search(r"(?i)\benregistrée?\b", window)
        reg_window = text[m.start() + reg.start():m.start() + reg.start() + 250].split(";")[0].split("\n\n")[0] \
            if reg else ""
        cited = {"act": act, **({"subject": m.group("subject").strip()} if m.re is CITED_CONTRACT and m.group("subject")
                                else {}), "date": iso, "date_text": date_text, "notary": notary_name,
                 "form": "private" if re.search(r"(?i)sous\s+seing\s+privé", window) else
                 "public" if re.search(r"(?i)\bnotaire\b|\bM\s*e\b|\bMe\b|minist[eè]re\s+de|devant", window) else None,
                 # `enregistré à X, le …`, not a bare `enregistré et publié` (the next date is something else)
                 "registration": registration(reg_window) if reg and re.match(
                     r"(?i)enregistrée?\s*,?\s*(?:à|au|le|en\s+date|sans|gratis|\w+\s+rôles?|\d)", reg_window) else None,
                 "text": window.strip(),
                 "at": (m.start(), m.start() + len(window))}  # offsets: to find the firm the act describes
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
