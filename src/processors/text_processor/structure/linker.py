""" Rule-based linking of NER entities into a company record and party records.

    Parties are the persons (and firms such as `Van Cutsem fils et Cie`). A party's segment runs from its name to the
    next party or a hard boundary: `;`, a blank line (paragraph break), a list number (`2°`, `7.`), or a sentence end
    that is not an abbreviation (`M.`, `MM.`, `Me`, an initial). Inside the segment, its attributes: occupations,
    roles, residence (city after `demeurant / domicilié à`, with the bracket qualifier, street, country), quantities
    (shares or votes, by the noun), securities, share value. Right before the name (<= PRE chars, same clause): its
    title (-> gender) and a role or occupation (`le notaire X`). The company record comes from the act header
    (`4673. — Name, legal form, à City. — Act.`) and from deed-wide patterns (seat, capital, date, registration).
    Everything not used is returned as unlinked.

    Sections: a published deed is the deed itself followed by annexes (procurations before other notaries, with their
    own witnesses, registration and legalisation). A section opens at a paragraph `Par-devant / Devant Me X, notaire`;
    the first opening (or the text start of a private deed, `Entre les soussignés`) is the deed, later ones annexes;
    `Pour expédition` and `Déposé au greffe` close the deed. The deed is checked to hold the statutes (`Art. 1er`).
    Every mention gets its `section`.

    Roles (`roles` of a mention): party (a listed comparant of the deed), founder (a party of a deed that founds the
    company), liquidator, administrator / auditor / director (appointed in a `sont nommés … :` list), partner,
    subscriber, representative, notary, witness, official (registration, legalisation); `mentioned` when none applies.
    Functions are also kept with their change (`functions` of a mention -> `positions` of a person: {position, of,
    change: appointed | left | in office}); the export moves them out of the roles (export.FUNCTION_ROLES).
    Attributes: the full occupation (full_occupations), the city typed as domicile / residence / seat with the street
    address and region after it (place_of), relatives once on the dependent person, minors represented by their
    guardian, a firm represented by the persons listed under it.

    Input entities: dicts with label, text, start, end (offsets in the deed text) and optionally confidence.
"""

import re

from src.processors.text_processor.structure.acts import ACTS as _ACTS
from src.processors.text_processor.structure.merge import merge_parties, parse_name, surname_text
from src.processors.text_processor.structure.statutes import place_parts, street_span
from src.utils.gliner_utils.conventions import (COURT, city_qualifier, is_firm, lexicon_type, money_kind,
                                                quantity_kind)

REPRESENTED = re.compile(r"(?i)représenté(?:e|s|es)?\s+(?:ici\s+|aux\s+présentes\s+)?par|par\s+l['’]intermédiaire\s+de|"
                         r"vertegenwoordigd\s+door|represented\s+by")
REPRESENTS = re.compile(r"(?i)(?:(?:au\s+nom\s+et\s+)?(?:comme|en\s+qualité\s+de)\s+(?:son\s+)?mandataire\s+(?:spécial\s+|"
                        r"général\s+)?|(?:comme\s+)?se\s+portant\s+fort(?:\s+et\s+puissant)?\s+|"  # `se portant fort de M. X`
                        r"\bau\s+nom\s+(?:et\s+pour\s+compte\s+)?|"
                        # `agissant tant en son nom personnel qu'en celui et commémandaire de son fils, M. X`
                        r"\ben\s+celui\s+(?:et\s+(?:comme\s+)?\w+\s+)?|\bau\s+nom\s+et\s+comme\s+\w+\s+)"
                        r"de\s+(?:(?:son|sa|ses)\s+[a-zà-ÿ-]+\s*,?\s+)?(?:M|Mme|MM|Mlle)\.?\s*$")
# who manages: `MM. A et B continueront à gérer, administrer et signer pour la société`, `M. X gérera seul la société`
MANAGES = re.compile(r"(?i)\b(?:continueront|continuera)\s+à\s+(?:gérer|administrer)\b|\b(?:géreront|gérera|"
                     r"(?:seront|sera)\s+chargée?s?\s+de\s+la\s+gestion)\b")
# a position taken in the deed: Dutch `… er gebruik zal van maken als bestuurder`, `… optreden als zaakvoerder`
AS_POSITION = re.compile(r"(?i)\bals\s+((?:afgevaardigde?\s+)?(?:bestuurder|zaakvoerder|beheerder|vereffenaar|boekhouder|"
                         r"boeken\s+rekeninghouder|rekeninghouder|voorzitter|commissaris))\b")
# a partner leaving or joining (`M. Robert Peters se retire de la société et M. Prosper Keulemans y prend sa part`)
PARTNER_OUT = re.compile(r"(?i)\bse\s+retire(?:nt)?\s+de\s+la\s+société|\bcède(?:nt)?\s+(?:sa|leurs?)\s+parts?|"
                         r"\bs['’]est\s+retirée?\s+de\s+(?:ladite|la|cette)\s+société|\bse\s+sont\s+retirée?s\s+de\s+"
                         r"(?:ladite|la|cette)\s+société")
PARTNER_IN = re.compile(r"(?i)\b(?:y\s+)?pren(?:d|nent)\s+(?:sa|leur)\s+(?:part|place)|\bentre(?:nt)?\s+dans\s+la\s+société|\best\s+admise?\s+"
                        r"(?:comme|en\s+qualité\s+d['’])\s*associée?")
# an appointment in a sentence: `MM. A et B sont nommés administrateurs en remplacement de MM. C et D`
INLINE_APPOINTED = re.compile(r"(?i)\b(?:sont|est|ont\s+été|a\s+été)\s+(?:à\s+l['’]unanimité\s+|pour\s+la\s+première\s+fois\s+)?"
                              r"(?:nommée?s?|réélue?s?|élue?s?|"
                              r"désignée?s?|maintenue?s?)\s+(?:à\s+l['’]unanimité\s+)?(?:aux\s+fonctions\s+de\s+|"
                              r"en\s+qualité\s+de\s+|comme\s+)?(administrat\w*|commissaires?|directeurs?|gérants?|"
                              r"liquidateurs?)")
# a position held in the deed's own company, written after the name: `M. Léonard Poncelet, gérant de la société`,
# `MM. Charles Poncelet et Collin, commissaires` (not `directeur-gérant de la Société A. Cabany`: another firm)
OWN_POSITION_AFTER = re.compile(r"(?i)^(?:\s+responsables?)?(?:\s+de\s+(?:la|ladite|cette)\s+(?:présente\s+|dite\s+|susdite\s+)?société"
                                r"(?=\s*(?:[,;.)]|$)|\s+(?:et|qui|en|pour|à|dans|demeurant|domicilié)\b)|\s*(?:[,;.)]|\bet\b|$))")
# `gérant responsable de la Société en commandite simple Félix de Lannoy et Cie`: of the firm named, if it is the
# deed's own company
OWN_FIRM_AFTER = re.compile(r"(?i)^(?:\s+responsables?)?\s+de\s+la\s+société\s+(?:en\s+nom\s+collectif|en\s+commandite"
                            r"(?:\s+simple|\s+par\s+actions)?|anonyme|coopérative)\s+(?:«\s*)?([^,;»\n]{3,80}?)\s*(?:»|,|;|\s+et\b|$)")
# the position written bare (not an occupation: `directeur de banque`, `commissaire-voyer`, `directeur adjoint`)
BARE_POSITION = re.compile(r"(?i)(?:vice-?\s*)?(?:président|présidente|administrat\w*|commissaires?|directeur|directrice|"
                           r"gérante?s?|liquidat\w*|associée?s?|commanditaires?|commandités?)(?:[\s-]+(?:délégués?|gérants?|responsables?|"
                           r"général|sortants?|commandités?|commanditaires?|du\s+conseil(?:\s+d['’]administration)?|"
                           r"démissionnaires?))*(?:\s+de\s+(?:la|ladite)\s+(?:dite\s+)?société)?")
# a signature on a line of its own (no `(Signé)`): `J.-A. SOHR.`, `Approuvé, ALPH. DE WAELE.`, `Pour extrait conforme :
# Le président du conseil d'administration, CHS DE HEMPTINNE.`
SIGN_LINE = re.compile(r"(?is)^\s*(?P<lead>(?:pour\s+(?:extrait|copie|expédition)(?:\s+(?:conforme|analytique|littéral))?\s*:?\s*)?"
                       r"(?:(?:lu\s+et\s+)?approuvé\s*,?\s*)?(?:\(\s*sign[ée]\s*\)\s*,?\s*)?)"
                       r"(?:(?:le|la|les)\s+(?P<role>[a-zéèêàç'’ -]{3,70}?)\s*[,:]\s*)?(?P<names>[^\n]+?)\s*\.?\s*$")
CAPS_NAME = re.compile(r"(?:(?:[A-ZÀ-Ý][a-zà-ÿ]{0,3}\.|[A-ZÀ-Ý]{2,4}\.?)(?:\s*-?\s*(?:[A-ZÀ-Ý][a-zà-ÿ]{0,3}\.|[A-ZÀ-Ý]\.))*\s*)?"
                       r"(?:(?:DE|DU|VAN|VANDER|DER|DEN|LE|LA|DELLA|D['’])\s*)*[A-ZÀ-Ý][A-ZÀ-Ý'’-]{2,}(?:[\s-]+[A-ZÀ-Ý][A-ZÀ-Ý'’-]{2,})?")
# what may stand beside a signed name: honorifics, nobility, `fils`, `née X`
NAME_RESIDUE = re.compile(r"(?i)^[\s.,()]*(?:(?:M|MM|Mme|Mlle|Me|Mr|Dr|Vve|Veuve|Wwe|Bon|B°r|Bo?n|Cte|Vte|V°e|le|la|baron|comte|"
                          r"chevalier|vicomte|jonkheer|fils|père|jr|junior|aîné|cadet|née\s+\S+|épouse\s+\S+|epse|ép|sign[ée]|get)\.?"
                          r"[\s.,()]*)*$")
NOT_NAME = re.compile(r"(?i)^(?:tome|titre|chapitre|article|statuts|annexe|moniteur|belge|recueil|société|societe|actes?|"
                      r"bilan|actif|passif|total|compte|profits|pertes|situation|inventaire|extrait|procès|assemblée|"
                      r"liste|actionnaires|souscripteurs|observations?|résumé|divers|néant|idem|pièces|annexées?|annexes)$|^[IVXLCDM]{2,}$")
SIGN_NEAR = re.compile(r"(?i)enregistr|déposé|geregistreerd|neergelegd|pour\s+(?:extrait|copie|expédition)|\(\s*sign|approuvé|"
                       r"dont\s+acte|fait\s+(?:et\s+passé|double|à)|waarvan\s+akte")
# the active voice: `(l'assemblée) nomme gérant de la société M. Paul Poncelet`
ACTIVE_APPOINTED = re.compile(r"(?i)\b(?:nomme|nomment|réélit|réélisent|renomme|désigne|désignent)\s+(?:comme\s+|en\s+qualité\s+de\s+|"
                              r"aux\s+fonctions\s+de\s+)?(administrat\w*|commissaires?|directeurs?|gérants?|liquidateurs?)\b")
# an item of an appointment list: `Sont réélus à l'unanimité : 1° En qualité d'administrateur : M. X ;`
QUALITY_ITEM = re.compile(r"(?i)en\s+qualité\s+d(?:e\s+|['’]\s*)(administrat\w*|commissaires?|directeurs?|gérants?|"
                          r"liquidateurs?)\s*:")
# an appointment by its verb: passive (`sont réélus`, not `ci-après nommé`), or active before the person (`Le conseil
# nomme M. X, président du conseil`; not `sous la présidence de M. X, liquidateur, qui désigne comme secrétaire …`)
PASSIVE_APPOINTED = re.compile(r"(?i)\b(?:sont|est|ont\s+été|a\s+été|seront|sera)\s+(?:[\wà-ÿ'’]+\s+){0,3}?(?:nommée?s?|réélue?s?|"
                               r"élue?s?|désignée?s?|renommée?s?)\b")
ACTIVE_VERB = re.compile(r"(?i)\b(?:nomme|nomment|réélit|réélisent|renomme|élit|élisent)\b")
APPOINTING = re.compile(r"(?i)\b(?:nommée?s?|réélue?s?|élue?s?|désignée?s?|renommée?s?|nomme|réélit)\b")
# a resignation that names the position, not the person: `le gérant de la société donnant sa démission`
RESIGNS = re.compile(r"(?i)\b(?:le|la)\s+(gérant|gérante|administrateur|directeur|commissaire|liquidateur)\b[^.;]{0,50}?"
                     r"\b(?:donn\w*|offr\w*|présent\w*|remet\w*|a\s+donné|a\s+offert)\s+sa\s+démission")
COMPARANTS = re.compile(r"(?i)ont\s+comparu|a\s+comparu|est\s+compar(?:u|a)|entre\s+les\s+soussigné(?:e)?s|sont\s+comparus|"
                        r"(?:formée?\s+)?\bentre\s*:|"
                        # `il a été formé à Anvers, entre M. A et M. B`, `acte … entre les sieurs A et B`
                        r"\bentre\s+(?:les\s+(?:sieurs|dames|demoiselles|nommés)\s+)?(?=(?:M|MM|Mme|Mlle|Mlles)\.?\s+(?-i:[A-ZÀ-Ý])"
                        r"|(?-i:[A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)?\s+[A-ZÀ-Ý]))|"
                        r"zijn\s+verschenen|(?:^|\n)\s*verschenen\b|tusschen\s+de\s+ondergeteekenden\s*:|have\s+appeared|"
                        r"(?:^|\n)[ \t]*les?\s+soussignée?s\s*:|"
                        # an extract: `Il résulte : Que MM. A, d'une part, et B, d'autre part, …`, `Il résulte que M. X …`
                        r"\bil\s+(?:résulte|appert)\s*:?\s*(?:que\s+)?(?=(?:M|MM|Mme|Mlle|Mlles)\.?\s+(?-i:[A-ZÀ-Ý]))|"
                        r"\bil\s+(?:résulte|appert)\s*:\s*que\s+(?=(?:M|MM|Mme|Mlle|Mlles)\.?\s+(?-i:[A-ZÀ-Ý]))|"
                        # `Il résulte d'un acte passé devant Me X, …, témoins à ce requis que : D'une part M. A …`
                        # (also the OCR's `résultat`)
                        r"\bil\s+(?:résult(?:e|at)|appert|conste)\s+d['’]un\b[^;]{0,400}?\bque\s*:?\s*"
                        r"(?:d['’]une\s+part\s*:?\s*)?(?=(?:M|MM|Mme|Mlle|Mlles)\.?\s+(?-i:[A-ZÀ-Ý]))")
# no comparants formula: the numbered list that opens an extract (`Suivant acte avenu devant Me X … : 1° M. A ;
# 2° M. B …`, Dutch `Uit eene aktie … 1° De heer A …`), before any appointment or meeting
FIRST_LIST = re.compile(r"(?:^|\n)[ \t]*(?=1\s*[°º)]\s*(?:(?:M\.|MM\.|Mme|Mlle|Mr\.?|Dame|Demoiselle|De\s?heer|Mijnheer|"
                        r"Mevrouw|Juffrouw)\s|(?-i:[A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)*,?\s+[A-ZÀ-Ý])))", re.I)
_FOLLOWS = True  # the next item after `;` / `en` counts as listed (switch for audits)
_INLINE_LIST = True  # every name of an inline `entre MM. A, B, …, et Mme C` list is a party (switch for audits)
_NESTED_DROP = True  # a person's name inside a firm name is no mention of him (switch for audits)
# `Lambotte, Paul-Félix, d'une part`: a name written surname first
SURNAME_FIRST = re.compile(r"(?-i:\b([A-ZÀ-Ý][a-zà-ÿ'’]+(?:\s+(?:de|van|der|den|De|Van|Vander|Vanden)\s*[A-ZÀ-Ý][a-zà-ÿ'’]+)?)"
                           r",\s+([A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)*))\s*,\s*(?=d['’](?:une|autre)\s+part|demeurant|"
                           r"domicilié|wonende|née?\s+(?:à|le)\b)", re.I)
CLOSING = re.compile(r"(?i)\blesquel(?:s|les)\b|il\s+a\s+été\s+convenu|ont\s+arrêté|déclarent\s+(?:constituer|"
                     r"former)|art\.?\s*1(?:er)?\b|a\s+été\s+faite?\s+la\s+convention|(?:^|\n)\s*(?:welke|dewelke)\b")
# after `entre M. A et M. B` (no list of comparants): the parties end where the sentence goes on
ENTRE_CLOSING = re.compile(r"(?i)(?<!['’])\bune\s+société\b|\bil\s+appert\b|\bont\s+formé\b|\bsous\s+la\s+(?:raison|firme)\b|"
                           r",?\s+que\s+(?:la|le|les|cette|ladite)\b|"
                           r";\s|(?<!(?-i:[A-ZÀ-Ý]))(?<!\bMM)(?<!\bMme)(?<!\bMlle)\.\s|\n\n(?![ \t]*(?:tous|toutes|l['’]un)\b)")
# the subjects of a constitution: `M. Henri Boland, …, et M. Edouard Kupper, …, ont déclaré avoir constitué entre eux`
CONSTITUTE = re.compile(r"(?i)\b(?:ont\s+déclaré|déclarent)\s+(?:avoir\s+)?(?:constitué|formé|constituer|former)\b|"
                        r"\b(?:ont\s+formé|forment|constituent)\s+(?:entre\s+(?:eux|elles)\s+)?(?:une|la)\s+société\b|"
                        r"\bverklaren\s+(?:bij\s+deze\s+)?aan\s+te\s+gaan\b|"
                        # `M. A, …, et M. B, …, Ont constitué entre eux une société`, `ont fondé … une société`
                        r"\bont\s*,?\s*(?:par\s+(?:ces|les)\s+présentes\s*,?\s*)?constitué\s+(?:entre\s+(?:eux|elles)\s+)?"
                        r"une\s+(?:société|association)\b|\bont\s+fondé\b[^.;]{0,100}?\b(?:société|association)\b")
# the next of a list joined to the one before: `M. X, …, et M. Y`, `Alphonse De Waele, et Auguste Bogaert`
JOINED = re.compile(r"(?i)(?:^\s*(?:,|et|&|en)\s*$|(?:,\s*|\s)(?:et|en)\s+(?:de\s+)?(?:(?:M|MM|Mme|Mlle|Me|Mr)\.?\s*|"
                    r"(?:le\s+sieur|la\s+dame|dame|demoiselle|mijnheer|juffrouw|jufvrouw|den\s+heer|de\s+heer)\s+)?$)")
# `Tous deux négociants à Bruxelles` opening a paragraph: the attributes of the list before it
PLURAL_LEAD = r"(?:tous|toutes)\s+(?:deux|trois|quatre|cinq|les\s+deux)|l['’]un\s+et\s+l['’]autre|beiden?|allen"
TOP_LEVEL = re.compile(r"(?:^|\n)\s*\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?)")
# `directeur du collège royal à Ath`: a few lowercase words of the occupation before the city
LONG_OCCUPATION = re.compile(r"^\s*(?:du|de\s+la|de\s+l['’]|des|de|au|aux)\s+[a-zà-ÿ'’ -]{2,40}?\s+(?:à|au|en)\s*$")

# the full occupation (a post-step on the occupation spans): `ancien notaire`, `ex-bourgmestre` on the left; on the
# right its complement up to a comma, `à <City>` or the residence (`négociant en métal`, `professeur au collège royal`,
# `ingénieur au chemin de fer de l'ouest français`); not a place (`négociant de Gand,`), a person (`employé de M. X`)
# or the deed's company (`de ladite société`)
OCC_LEFT = re.compile(r"(?i)(?<![\w-])(?:ancien(?:ne)?s?\s+|ex-\s*)$")
OCC_RIGHT = re.compile(r"(?i)^(?:en|au|aux|à\s+la|à\s+l['’]|de\s+la|de\s+l['’]|des|du|de|d['’])(?:(?<=['’])|\s+)"
                       r"(?=[\wà-ÿ«])(?!(?:la\s+même\s+|même\s+)?résid|(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+\s*(?:[,;.]|$)|(?:M|MM|Mme|Mlle|Me)\b|son\b|sa\b|"
                       r"ses\b|leurs?\b|cette\b|ce\b|ces\b|ladite\b|lesdite?s\b|la\s+(?:dite|susdite|présente)\b|"
                       r"la\s+soci|l['’]acte\b|\d)"
                       r"[^,;:\n()]{1,70}?(?=\s*(?:[,;:()]|\.\s|\.$|\n|$)|\s+(?:à|lez|sous)\s+(?-i:[A-ZÀ-Ý])|"
                       r"\s+(?:et\s+)?(?:demeurant|domicilié|résidant|habitant|y\s+demeurant|né|née|agissant|époux|"
                       r"épouse|veuve|fils|fille)\b)")
ANCIEN_AFTER_NAME = re.compile(r"^\s*,\s*((?:ancien(?:ne)?|ex-)\s*[a-zà-ÿ][a-zà-ÿ-]{2,})(?=[\s,;.])")
SHARE_WORD = re.compile(r"(?i)\b(?:actions?|parts?|obligations?|titres?|coupons?)\b")
# `6,000 francs par chacun des MM. Devillez et 4,000 francs par chacun des autres associés`: a sum per person (a
# contribution, read by statutes.contributions), not the value of a share
PER_PERSON = re.compile(r"(?i)^\s*(?:par|pour)\s+(?:chacun\b(?!e)|chacune\s+des\s+(?:associées|comparantes)|"
                        r"associée?s?\b|tête|personne|comparante?s?\b)")
OCC_PAIR = re.compile(r"^\s+et\s+$")  # `commissionnaire et expéditeur`: one occupation
NO_OCCUPATION = re.compile(r"(?i)(?<![\w-])sans\s+(?:profession|état|emploi|occupation)(?![\w-])")
# the kind of an actor's city, by the words before it (persons: domicile; notaries: residence; firms: seat)
SEAT_CUE = re.compile(r"(?i)(?:siège(?:\s+social)?(?:\s+est\s+(?:fixé|établi))?|établie?s?|sise?s?|"
                      r"gevestigd)\s+(?:à|au|en|te|in)\s*$")
HOME_CUE = re.compile(r"(?i)(?:demeur\w*|domicili\w*|habit\w*|wonende|woonachtig|inwoners?\s*)\s+(?:à|au|en|te|in|van)\s*$")
OFFICE_CUE = re.compile(r"(?i)(?:résid\w*|de\s+résidence|ter\s+standplaats|standplaats)\s+(?:à|au|en|te|in|van)\s*$")


def model_span(e: dict) -> list[dict]:
    """ The entities as the model gave them, before a post-step changed them (kept in `ner`). """
    return e.get("ner") or [{k: e[k] for k in ("label", "text", "start", "end", "confidence") if k in e}]


def full_occupations(text: str, entities: list[dict]) -> list[dict]:
    """ Occupation spans widened to the full occupation (OCC_LEFT, OCC_RIGHT), two joined by `et` as one, a lexicon
        word relabelled (`commissionnaire` is an occupation, not a corporate position) and `sans profession` added. """
    places = {e["start"] for e in entities if e["label"] in ("city", "country", "person")}
    added = []
    for p in entities:  # `M. François Fournier, ancien sous-préfet`: the NER missed it, the `ancien` formula holds
        m = ANCIEN_AFTER_NAME.match(text[p["end"]:p["end"] + 60]) if p["label"] == "person" else None
        if m and not any(e["label"] in ("occupation", "corporate_position") and e["start"] < p["end"] + m.end(1)
                         and p["end"] + m.start(1) < e["end"] for e in entities):
            a, b = p["end"] + m.start(1), p["end"] + m.end(1)
            added.append({"label": "occupation", "text": text[a:b], "start": a, "end": b, "confidence": 1.0,
                          "rule": "ancien"})
    entities = sorted(entities + added, key=lambda e: (e["start"], -e["end"]))
    out = []
    for e in entities:
        if e["label"] in ("occupation", "corporate_position"):
            words = e["text"].split()  # `agents commissionnaires`: the lexicon word may close the span
            kind = lexicon_type(e["text"]) or (lexicon_type(words[-1]) == "occupation" and len(words) > 1
                                               and "occupation" or None)
            e = {**e, "label": kind, "ner": model_span(e)} if kind and kind != e["label"] else e
        if e["label"] == "occupation":
            start, end = e["start"], e["end"]
            left = OCC_LEFT.search(text[max(0, start - 12):start])
            start -= len(left.group(0)) if left else 0
            gap = re.match(r"[ \t]+", text[end:end + 4])  # the complement follows after a space
            right = OCC_RIGHT.match(text[end + gap.end():end + gap.end() + 90]) if gap else None
            if right and SHARE_WORD.search(right.group(0)):  # `propriétaire de dix actions`: a holding
                right = None
            if right:
                head = end + gap.end() + len(re.match(r"\S+\s*", right.group(0)).group(0))
                if not any(head <= a <= head + 2 for a in places):
                    end += gap.end() + right.end()
            if (start, end) != (e["start"], e["end"]):
                e = {**e, "start": start, "end": end, "text": text[start:end], "ner": model_span(e)}
        out.append(e)
    joined = []
    for e in out:  # `commissionnaire et expéditeur`
        if joined and e["label"] == "occupation" and joined[-1]["label"] == "occupation" \
                and joined[-1]["end"] <= e["start"] and OCC_PAIR.match(text[joined[-1]["end"]:e["start"]]):
            joined[-1] = {**joined[-1], "end": e["end"], "text": text[joined[-1]["start"]:e["end"]],
                          "ner": model_span(joined[-1]) + model_span(e)}
            continue
        joined.append(e)
    for m in NO_OCCUPATION.finditer(text):
        if not any(e["start"] < m.end() and m.start() < e["end"] for e in joined):
            joined.append({"label": "occupation", "text": m.group(0), "start": m.start(), "end": m.end(),
                           "confidence": 1.0, "rule": "no occupation"})
    return sorted(joined, key=lambda e: (e["start"], -e["end"]))


def city_kind(text: str, record: dict) -> str:
    """ seat for a firm (also `demeurant à`) or after a seat cue; residence for `résidant à` or a notary;
        else domicile. """
    before = text[max(0, record["city"]["start"] - 40):record["city"]["start"]]
    if SEAT_CUE.search(before) or record["type"] == "organisation":
        return "seat"
    if OFFICE_CUE.search(before):
        return "residence"
    if HOME_CUE.search(before):
        return "domicile"
    if any(re.search(r"(?i)notai|notaris", v["text"]) for v in record["occupation"]):
        return "residence"
    return "domicile"


def place_of(text: str, record: dict, limit: int) -> None:
    """ The city's kind, and the street address and arrondissement / province / country written right after it. """
    city = record["city"]
    city["kind"] = city_kind(text, record)
    if city["kind"] == "seat" and record["type"] == "person":  # `propriétaire de parts de la Société X, ayant son
        record["city"] = record["city_qualifier"] = None      # siège à Anvers`: the firm's seat, not the person's
        return
    after = text[city["end"]:min(limit, city["end"] + 160)]
    cut = re.search(r";|\.\s|\n\n|\s+et\s+(?:de\s+)?(?:M|MM|Mme|Mlle|Me)\b|,\s*(?:M|MM|Mme|Mlle|Me)\.?\s|"
                    r",\s*(?:agissant|ici|représenté|lequel|laquelle|lesquels|tous|toutes)\b", after)
    after = after[:cut.start()] if cut else after
    if record["street_address"] is None:
        span = street_span(after)
        if span:
            a, b = city["end"] + span[0], city["end"] + span[1]
            record["street_address"] = {"text": text[a:b], "start": a, "end": b, "confidence": 1.0}
    parts = place_parts(after)
    for k in ("arrondissement", "province"):
        if parts.get(k):
            record[k] = parts[k]
    if parts.get("country") and record["country"] is None:
        i = city["end"] + after.find(parts["country"])
        record["country"] = {"text": parts["country"], "start": i, "end": i + len(parts["country"]), "confidence": 1.0}


# a company field is only filled with a value that looks like one (zero-shot NER mixes types here)
LEGAL_FORM = re.compile(r"(?i)soci[ée]t[ée]|commandite|anonyme|coopérative|nom\s+collectif|vennootschap|"
                        r"maatschappij|compagnie|company|\bS\.\s?A\.")
FOUNDED = re.compile(r"(?i)(?:sous\s+la\s+dénomination\s+(?:de\s+)?|sous\s+la\s+raison\s+sociale\s+(?:de\s+)?|"
                     r"dénommée\s+|onder\s+de\s+benaming\s+|under\s+the\s+name\s+(?:of\s+)?)[«\"“\s]*$")

PRE = 30
ABBREVIATION = re.compile(r"(?:\b(?:M|MM|Mme|Mlle|Me|Dr|Mr|St|Ste|Cie|C°|n°|no|Art|art|fr|c|vol|fol|Vve|av|bd|ch)|"
                          r"\b[A-ZÀ-Ý]|\b[A-ZÀ-Ý][a-zà-ÿ]{0,2}|\d)$")
LIST_NUMBER = re.compile(r"(?:^|\n|\s)(\d{1,3})\s*[°º)]\s|(?:^|\n)\s*(\d{1,3})\.\s+(?=[A-ZÀ-Ý])")
RESIDENCE_CUE = re.compile(r"(?:demeur\w*|domi\w*|résid\w*|habit\w*|wonende|woonachtig|inwoners?\s*|standplaats)\s+"
                           r"(?:à|au|en|te|in)\s*$", re.IGNORECASE)
FEMALE = re.compile(r"^(?:m\s*\^\s*\{\s*me\s*\}|mme|madame|mlle|mademoiselle|veuve|vve|épouse|dame|demoiselle|"
                    r"mevrouw|weduwe|juffrouw)(?![\wà-ÿ])\.?",
                    re.IGNORECASE)
MALE = re.compile(r"^(?:m|mm|monsieur|messieurs|mr|sieur|sieurs|heer|heeren|baron|comte|chevalier|vicomte|dr)"
                  r"(?![\wà-ÿ^])\.?",
                  re.IGNORECASE)
PARTY_TYPES = {"person"}
OPENING = re.compile(r"(?i)(?:^|\n)[ \t]*((?:par-?\s?devant|pardevant|devant)\s+(?:m\s*[ec.^]|me\b|maître|nous)[^\n]{0,120})")
PROCURATION = re.compile(r"(?i)constitu\w*\s+(?:pour\s+)?(?:son|leur|sa)\s+mandataire|procuration|donne\s+pouvoir")
STATUTES = re.compile(r"(?i)\bart(?:icle)?\.?\s*1(?:er)?\b[.\s]|souscrits?\s+comme\s+suit")
DEED_CLOSING = re.compile(r"(?i)pour\s+expédition|\(?déposé\s+au\s+greffe")
# the same founding formulas as the deed record (acts.ACTS), so that act type and founder roles agree
FOUNDING = re.compile("(?i)" + dict(_ACTS)["constitution"])
LIQUIDATION = re.compile(r"(?i)chargée?s?\s+de\s+(?:la\s+)?liquidation|nommée?s?\s+liquidat(?:eur|rice)s?")
# `sont nommés administrateurs pour la première fois :` / `Sont nommés pour la première fois à ces fonctions :`
# `sont nommés administrateurs :`, `a nommé comme administrateurs :`, `désigne en qualité de commissaires :`
APPOINTED = re.compile(r"(?i)\b(?:(?:sont|est|ont\s+été|a\s+été)\s+(?:nommée?s?|désignée?s?|élue?s?)|(?:a|ont)\s+(?:nommé|désigné|élu)|"
                       r"nomme(?:nt)?|désigne(?:nt)?|élit|(?:worden|wordt)\s+benoemd)\b([^.:;]{0,80}?):")
APPOINTED_ROLE = [(re.compile(r"(?i)administrat"), "administrator"), (re.compile(r"(?i)commissaire"), "auditor"),
                  (re.compile(r"(?i)liquidat"), "liquidator"), (re.compile(r"(?i)gérant"), "manager"),
                  (re.compile(r"(?i)directeur|directrice"), "director")]
# a function in a company, by its words (the first that matches): `directeur-gérant` = `gérant` (manager)
POSITIONS = [(r"vice-?\s*président", "vice-chairman"), (r"président\s+du\s+conseil", "chairman"),
             (r"administrat\w*[-\s]+délégué", "managing director"), (r"administrat", "administrator"),
             (r"commissaire", "auditor"), (r"directeur[-\s]+gérant|\bgérante?s?\b", "manager"),
             (r"directeur|directrice", "director"), (r"liquidat", "liquidator"),
             (r"commanditaire", "limited partner"), (r"\bassociée?s?\b", "partner"),
             (r"agent\s+comptable|\bcomptable\b", "accountant"), (r"fondée?\s+de\s+pouvoirs?", "proxy holder"),
             # Dutch
             (r"onder-?voorzitter", "vice-chairman"), (r"\bvoorzitter", "chairman"), (r"afgevaardigde?\s+beheerder",
             "managing director"), (r"\bbeheerders?\b", "administrator"), (r"\bcommissaris(?:sen)?\b", "auditor"),
             (r"zaakvoerders?|\bbestuurders?\b", "manager"), (r"\bdirecteurs?\b", "director"),
             (r"vereffenaars?", "liquidator"), (r"boekhouders?|rekeninghouders?", "accountant"),
             (r"\bvennoot|\bvennooten\b|deelgenoot", "partner")]


def position_of(words: str) -> str | None:
    """ The canonical position of a function's words (`directeur-gérant` -> manager), else None. """
    return next((name for pattern, name in POSITIONS if re.search("(?i)" + pattern, words)), None)


def signing_for(text, at, parties, records, entities, header) -> int | None:
    """ The firm a signature is given for: None for the deed's company (no other firm named in the lines before the
        signature, or the firm of the deed's title), the firm's mention, or -1 for a firm that is no actor. """
    from src.processors.text_processor.structure.merge import firm_key
    window = (max(0, at - 150), at)
    gap = text[window[0]:at]
    cut = gap.rfind("\n\n")
    floor = window[0] + (cut + 2 if cut >= 0 else 0)
    named = [e for e in entities if e["label"] == "organization_name" and floor <= e["start"] and e["end"] <= at]
    if not named:
        return None
    e = named[-1]
    firm = next((k for k, p in enumerate(parties) if records[k]["type"] == "organisation"
                 and firm_key(p["text"]) == firm_key(e["text"])), None)
    if firm is not None:
        return firm
    titled = header and any(x["label"] == "organization_name" and header[0] <= x["start"] < header[1]
                            and firm_key(x["text"]) == firm_key(e["text"]) for x in entities)
    return None if titled else -1


def add_function(record: dict, position: str, change: str, of: int | None = None) -> None:
    """ A function of a mention in the deed's company (of None) or in a firm (its mention): change appointed (`sont
        nommés`, `est réélu`, `chargés de la liquidation`, joining partner), left (`en remplacement de`, retiring
        partner) or in office (signing as such, a listed partner's position). """
    entry = (position, change, of)
    if entry not in record.setdefault("functions", []):
        record["functions"].append(entry)


LIST_LINE = re.compile(r"^\s*(?:MM?\.|Mme|Mlle|Me|M\^\{me\}|[A-Z]\.\s|\d{1,2}\s*[°º)]|[-–•])")
# `Présent comme témoins M. X, …, et M. Y`, `Témoins : MM. …`, Dutch `Als getuigen : …`
WITNESSES_AFTER = re.compile(r"(?i)(?:présents?\s+comme|aanwezig\s+als|als)\s+(?:témoins?|getuigen)\s*:?\s*|"
                             r"(?:^|\n)[ \t]*(?:témoins?|getuigen)\s*:\s*")
# `en présence d'Étienne Savoye, marchand, et Léopold Brunel, zingueur, tous deux demeurant à Ath, témoins requis`
IN_PRESENCE = re.compile(r"(?i)en\s+(?:la\s+)?présence\s+(?:de|d['’]|des|du)\s*|in\s+(?:de\s+)?tegenwoordigheid\s+van\s*")
# a corporate position at another institution is an occupation: `directeur du collège royal à Ath`
OUTSIDE_POSITION = re.compile(r"(?i)^\s*(?:du|de\s+la|de\s+l['’]|des)\s+(?!(?:dite|présente|susdite|même|nouvelle)\s+soci|"
                              r"soci|compagn|firme|maison|conseil|"
                              r"assemblée|commission|établissement)[a-zà-ÿ]")
GENERIC_ROLE = re.compile(r"(?i)\b(?:des|aux|les|tous\s+les)\s+$")
# what may stand between an occupation and the name after it: `le notaire X`, `M. le docteur X` (not `…, Ligot`)
# what may stand between an occupation / position and the name after it: punctuation, titles, nobility, `(signé)`
# and a few qualifying words (`mon mandataire spécial M. X`, `Le receveur, (signé) X`, `comme scrutateurs MM. le comte
# X`, `Est nommé commissaire, M. X`); not a verb or another phrase (`élu administrateur en remplacement de M. X`,
# `le président désigne M. X`, `mandataire de sa mère Mme X`)
BEFORE_NAME_GAP = re.compile(r"(?i)^(?:[\s,:]|\(?\s*(?:sign[ée]|geteekend|get\.?)\s*\)?|(?:M|MM|Mme|Mlle|Me|Mr|Dr)\.?(?=\s)|"
                             r"\b(?:le|la|l['’]|les|comte|baron|chevalier|écuyer|vicomte|jonkheer|spécial|spéciale|"
                             r"général|générale|délégué|déléguée|intérimaire|suppléant|titulaire|honoraire|comme|"
                             r"geteekend|get|de|des)\b\.?)*$")
# after these the person named is the principal, not the holder (`en qualité de mandataire de M. X`)
PRINCIPAL_AFTER = re.compile(r"(?i)\b(?:mandataire|représentant|fondé\s+de\s+pouvoirs?|procureur)\b.*\bde\b")
# `ledit M. Choisy`: a bare surname that refers back to a person named before
ANAPHOR = re.compile(r"(?i)\b(?:ledit|ladite|lesdits|lesdites|susdit|susdite|prédit|prédite|précité|précitée)\s+"
                     r"(?:(?:M|MM|Mme|Me)\.?\s*)?$")
KIN = {"fils": "son", "fille": "daughter", "frère": "brother", "sœur": "sister", "soeur": "sister",
       "beau-frère": "brother-in-law", "belle-sœur": "sister-in-law", "belle-soeur": "sister-in-law",
       "gendre": "son-in-law", "bru": "daughter-in-law", "belle-fille": "daughter-in-law", "père": "father",
       "mère": "mother", "époux": "husband", "mari": "husband", "épouse": "wife", "epouse": "wife", "epse": "wife", "ép.": "wife", "femme": "wife",
       "neveu": "nephew", "nièce": "niece", "oncle": "uncle", "tante": "aunt", "cousin": "cousin", "cousine": "cousin",
       # Dutch
       "zoon": "son", "dochter": "daughter", "broeder": "brother", "broer": "brother", "zuster": "sister",
       "zus": "sister", "schoonbroeder": "brother-in-law", "schoonzuster": "sister-in-law", "schoonzoon": "son-in-law",
       "schoondochter": "daughter-in-law", "vader": "father", "moeder": "mother", "echtgenoot": "husband",
       "man": "husband", "echtgenoote": "wife", "echtgenote": "wife", "huisvrouw": "wife", "vrouw": "wife",
       "neef": "nephew", "nicht": "niece", "oom": "uncle", "tante": "aunt",
       "veuf": "widower", "weduwnaar": "widower", "weduwenaar": "widower"}
KIN_WORD = r"(?:beau-frère|belle-s(?:œ|oe)ur|belle-fille|fils|fille|frère|s(?:œ|oe)ur|gendre|bru|père|mère|époux|mari|" \
           r"épouse|femme|neveu|nièce|oncle|tante|cousine?|zoon|dochter|broeder|broer|zuster|zus|schoon(?:broeder|zuster|" \
           r"zoon|dochter)|vader|moeder|echtgenoote?|echtgenote|man|huisvrouw|vrouw|neef|nicht|oom)"
KIN_OWNER = r"(?:son|sa|zijn|zijne|zijnen|haar|hare|haren)"  # Dutch `bijgestaan van haren echtgenoot`
# `M. Auguste Hooreman, son fils`, `la dame Elisabeth Thiry, négociante, son épouse` (an occupation in between)
KIN_AFTER = re.compile(rf"(?i)^\s*,?\s*(?:[a-zà-ÿ'’-]+(?:\s+[a-zà-ÿ'’-]+){{0,3}}\s*,?\s+)?{KIN_OWNER}\s+({KIN_WORD})\b")
# `à son beau-frère M. X`, `de son fils, M. Ferdinand Franck`
KIN_BEFORE = re.compile(rf"(?i)\b{KIN_OWNER}\s+({KIN_WORD})\s*,?\s+(?:(?:M|Mme|Mlle|Mr|den\s+heer|mijnheer|mevrouw)\.?\s*)?$")
# `Dame Marie Wyckhuyse, …, échtgenoote van den heer Constant Vander Haenge`, `Mme X, épouse de M. Y`: X wife of Y
SPOUSE_OF = re.compile(r"(?i)\b(épouse|epouse|epse|ép\.|femme|époux|mari|echtgenoote?|echtgenote|echtgenoot|huisvrouw|veuf|weduwe?naar)"
                       r"(?:\s+(?:séparée|séparé|divorcée)(?:\s+de\s+biens)?|\s+contractuellement\s+séparée\s+de\s+biens)?"
                       # `épouse de M. X`, and `épouse J.-B. Delmotte` (his name in apposition)
                       r"(?:\s+(?:de|d['’]|van)\s*|(?<=pouse)\s+|(?<=epse)\s+|(?<=ép\.)\s+|(?<=genoote)\s+)(?:feu\s+|wijlen\s+)?(?:(?:M|Mr|Mme|monsieur|madame|sieur|dame|den\s+heer|mijnheer|"
                       r"mevrouw|vrouw)\.?\s*)?$")
DISTINCTION = re.compile(r"(?i)\b(?:grand[- ])?(?:chevalier|officier|commandeur|grand[- ]cordon|grand-croix)\s+de\s+"
                         r"(?:l['’]ordre\s+(?:de\s+|du\s+)?(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+(?:\s+(?-i:[A-ZÀ-Ý])[\wà-ÿ'’-]+)*|"
                         r"la\s+Légion\s+d['’]honneur)")
# words that stand in the occupation slot but are no occupation (`M. Léopold de Tombeur, comparant`)
NOT_OCCUPATION = re.compile(r"(?i)^(?:comparants?|comparantes?|soussignée?s?|prénommée?s?|susnommée?s?|requérante?s?|"
                            r"intervenante?s?|présente?s?|ci-dessus\s+qualifiée?s?)$")
# a residence shared by the list before it: `…, agent commercial, ⏎ Domiciliés à Monceau`, `tous deux demeurant à X`
PLURAL_RESIDENCE = re.compile(r"(?i)(?:domiciliés|demeurant\s+(?:tous|l['’]un\s+et\s+l['’]autre)|(?:tous|toutes)\s+"
                              r"(?:deux|trois|quatre|cinq)\s+(?:demeurant|domiciliée?s|[a-zà-ÿ-]+(?:\s+[a-zà-ÿ-]+){0,2})|"
                              r"demeurant\s+l['’]un\s+et\s+l['’]autre|beiden?\s+(?:wonende|woonachtig|inwoners?\s*)|"
                              r"allen?\s+(?:twee\s+|drie\s+|vier\s+|vijf\s+)?(?:[a-z]+(?:\s+en\s+[a-z]+)?\s*,?\s*)?(?:wonende|woonachtig)|"
                              r"demeurant\s+ensemble|wonende\s+samen)\s+(?:à|au|en|audit|audite|te|van)\s*$")
# a role heading a signature list: `Les administrateurs : (Signé) A, B, C`
SIGNERS_ROLE = re.compile(r"(?i)\bl(?:es|e|a)\s+([a-zéèêàç-]+(?:\s+[a-zéèêàç-]+){0,2})\s*:\s*$")
# a person's name followed by `et Cie`: the name of a firm, not a person (`J.-B. Devillez et C ^{ie}`), also with
# more partners named before it (`MM. De Mélotte, de Noidans et Cie`)
FIRM_TAIL = re.compile(r"^(?:\s*,\s*(?:(?:[Dd]e|[Vv]an|[Dd]u|[Ll]e|[Dd]es|[Vv]ander)\s+)?[A-ZÀ-Ý][\wà-ÿ'’-]+){0,3}"
                       r"\s+(?:et|&)\s+C(?:ie|°|o\b|ompagnie|\s*\^\s*\{\s*ie\s*\}|le\b|\s+ne\b|\.?\s*1[06]\b|"
                       r"\s*\$\s*\^\s*\{\s*(?:ie|1[06])\s*\}\s*\$)")  # and the OCR's `Cle`, `C ne`, `C. 16`
# `détenteur d'actions au porteur privilégiées et libérées de la Société en commandite A. Cabany et Compagnie`
HOLDING = re.compile(r"(?i)\b(?:détenteur|détentrice|porteur|porteuse|propriétaire|possesseur|titulaire)s?\s+(?:de\s+|d['’])"
                     r"((?:\d[\d.,  ]*\s+)?(?:actions?|obligations?|parts?)[^.;]{0,70}?)\s+(?:de\s+la|du|de)\s+"
                     r"(?=(?-i:[A-ZÀ-Ý])|soci)")
SIGNED = re.compile(r"\((?:[Ss]ign[ée]|[Ss]igne)\)\s*,?\s*")  # `(Signé)`, `(signé)`
SIGNATURE_NAME = re.compile(r"^(?:(?:Veuve|Vve|M\.|Mme|Me)[ \t]+)?(?:(?:[A-ZÀ-Ý][a-zà-ÿ]{0,3}\.)(?:[ \t]*-?[ \t]*[A-ZÀ-Ý]\.)*[ \t]*)?"
                            r"[A-ZÀ-Ý][\wà-ÿ'’]+(?:-[A-ZÀ-Ý][\wà-ÿ'’]+)*(?:[ \t]+(?:de|van|der|le|la|De|Van|Le|La)?[ \t]*"
                            r"[A-ZÀ-Ý][\wà-ÿ'’-]+){0,2}(?=[ \t]+[a-zà-ÿ][a-zà-ÿ\s-]*$|$)")  # `Niemants avocat`
# `X, …, veuve de M. Y`: Y is her late husband, his surname her married name
WIDOW_OF = re.compile(r"(?i)\b(?:veuve|weduwe)\s+(?:de\s+|van\s+)(?:feu\s+)?(?:(?:M|Mr|wijlen)\.?\s*|monsieur\s+)?$")
# a town tagged as a person (`tribunal de première instance de Malines`)
PLACE_CONTEXT = re.compile(r"(?i)(?:tribunal|cour|justice\s+de\s+paix|greffe|chambre|conseil|province|ville|commune|"
                           r"arrondissement|canton|rechtbank|griffie)\b[^.;,]{0,40}\b(?:de|d['’]|à|te|van)\s*$")
# only these words may sit between a name and its attributes (and between two attributes): `X, ingénieur, demeurant à
# Bruxelles, rue Y, 11, propriétaire de dix actions`; any other word (`aux fins de me représenter à`) ends the chain
CONNECTOR = re.compile(r"^(?:[\s,:()\-–—]|(?:et|à|au|aux|en|de|du|des|la|le|les|l['’]|d['’]|un|une|demeur\w*|domi\w*|"
                       r"résid\w*|habit\w*|wonende|woonachtig|te|in|van|rue|numéro|n°|no|tous|toutes|deux|"
                       r"propriétaire|possesseur|titulaire|porteur|détenteur|souscrit|souscrire|souscripteur|"
                       r"qui|déclare|possède|actuellement|sans|profession|agissant|qualité|né|née|veuf|veuve|"
                       r"épouse|époux|fils|fille|ici|présent|présente|représenté|représentée|par|pour|"
                       r"lui|elle|même|son|sa|ses|nom|personnel|propre|dont|il|est|donnant|droit|ayant|soit|ensemble|"
                       r"avec|chacune|chacun|également|aussi|audit|audite|auxdits|susdit|susdite|ancien|ancienne|"
                       r"l['’]un|l['’]autre|beide|beiden|en|echtgenoote|echtgenoot|weduwe|inwoner|inwoners)\b)*$", re.IGNORECASE)


def boundaries(text: str) -> list[int]:
    """ Offsets where a party's clause ends. """
    out = {m.start() for m in re.finditer(rf";|\n\n(?![ \t]*(?:(?:domicili|demeur|résid|habit)\w*\s|{PLURAL_LEAD}\b))", text,
                                          re.IGNORECASE)}
    out |= {m.start(1) if m.group(1) else m.start(2) for m in LIST_NUMBER.finditer(text)}
    for m in re.finditer(r"[.!?](?=\s+[A-ZÀ-Ý(«])", text):
        if not ABBREVIATION.search(text[max(0, m.start() - 6):m.start()]):
            out.add(m.start())
    return sorted(out)


def value(e: dict) -> dict:
    return {k: e[k] for k in ("text", "start", "end", "confidence") if k in e}


def gender(title: str) -> str | None:
    return "female" if FEMALE.match(title.strip()) else "male" if MALE.match(title.strip()) else None


def place_as_person(text: str, e: dict, entities: list[dict]) -> bool:
    """ A one-word person without title that is a place elsewhere in the deed or follows a court or district word. """
    if e["label"] != "person" or len(e["text"].split()) != 1:
        return False
    if any(t["label"] == "honorific_title" and 0 <= e["start"] - t["end"] <= 3 for t in entities):
        return False
    places = {t["text"].strip().lower() for t in entities if t["label"] in ("city", "country")
              and (t["end"] <= e["start"] or e["end"] <= t["start"])}  # a place elsewhere, not this same span
    return e["text"].strip().lower() in places or bool(PLACE_CONTEXT.search(text[max(0, e["start"] - 80):e["start"]]))


def sections(text: str) -> list[dict]:
    """ [{start, end, label}] covering the text: `deed` and `annex: procuration <notary>` / `annex: <notary>`. """
    opens = [(m.start(1), m.group(1)) for m in OPENING.finditer(text)]
    if not opens or opens[0][0] > 0 and re.search(r"(?i)entre\s+les\s+soussignés|ont\s+comparu", text[:opens[0][0]]):
        opens = [(0, "")] + opens  # a private deed, or a deed that does not open with the notary formula
    elif opens[0][0] > 0:
        opens[0] = (0, opens[0][1])
    out = []
    for k, (start, head) in enumerate(opens):
        end = opens[k + 1][0] if k + 1 < len(opens) else len(text)
        notary = re.search(r"(?:M\s*\^?\s*\{?\s*[ec]\s*\}?|[Mm]aître|nous,)\.?\s+([A-ZÀ-Ý][^,]{1,60}?),?\s+notaire", head)
        name = notary.group(1).strip() if notary else ""
        kind = "procuration " if PROCURATION.search(text[start:end]) else ""
        out.append({"start": start, "end": end, "label": "deed" if k == 0 else f"annex: {kind}{name}".strip()})
    deed = next((sec for sec in out if STATUTES.search(text[sec["start"]:sec["end"]])), None)
    if deed is not None and deed["label"] != "deed":  # the statutes decide which section is the deed
        for sec in out:
            if sec["label"] == "deed":
                sec["label"] = "annex"
        deed["label"], deed["warning"] = "deed", "deed is not the first section"
    closing = DEED_CLOSING.search(text, out[-1]["start"]) if len(out) > 1 else None
    if closing:  # `Pour expédition : X, notaire` and the deposit belong to the deed
        out[-1]["end"] = closing.start()
        out.append({"start": closing.start(), "end": len(text), "label": "deed"})
    return out


def section_of(secs: list[dict], offset: int) -> str:
    return next((sec["label"] for sec in secs if sec["start"] <= offset < sec["end"]), "deed")


RECEVEUR_SIGNED = re.compile(r"(?i)le\s+receveur(?:\s+intérimaire|\s+p\.\s*i\.)?,?\s*\(?\s*sign[ée]\s*\)?\s*,?\s*"
                             r"(?-i:([A-ZÀ-Ý][A-ZÀ-Ý'’\-]+(?:\s+[A-ZÀ-Ý][A-ZÀ-Ý'’\-]+){0,3}))")


# a plural occupation shared by the list before it: `Tous propriétaires-industriels demeurant …`, `Tous trois
# négociants et domiciliés à …`, `alle vier mulders en kooplieden, wonende te …`
SHARED_LEAD = r"(?:(?:tous|toutes)(?:\s+(?:deux|trois|quatre|cinq|six|sept|huit|les\s+deux))?|alle(?:n)?(?:\s+(?:twee|drie|vier|vijf|zes))?|beiden?)"
SHARED_OCCUPATION = re.compile(rf"(?i)(?:^|[\s,;])(?-i:(?i:{SHARED_LEAD}))\s+((?!(?:demeurant|domicilié|wonende|woonachtig|inwoner|"
                               rf"présent|comparant|soussigné|majeur|ici|associé|deux|trois)\w*)[a-zà-ÿ][a-zà-ÿ'’-]+"
                               rf"(?:\s+(?:et|en|de|du|des|d['’]|van|in)?\s*[a-zà-ÿ][a-zà-ÿ'’-]+){{0,3}}?)"
                               rf"(?=\s*[,;.]|\s+(?:et\s+)?(?:demeurant|domiciliée?s|wonende|woonachtig|inwoners))")
SHARED_COUNT = {"deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8, "twee": 2, "drie": 3,
                "vier": 4, "vijf": 5, "zes": 6}


# a name the NER missed where it refers back to someone already named: `3° M. Jean, dit Joseph Massart, susnommé ;`,
# `MM. De Mélotte, Massart et Lhoist, susnommés` (only surnames of persons the NER did tag elsewhere are added)
_SAID = r"(?:susnommée?s?|prénommée?s?|préqualifiée?s?|susdite?s?|ci-dessus\s+(?:nommée?s?|qualifiée?s?)|voornoemd|voormeld)"
_WORD = r"(?:[A-ZÀ-Ý][\wà-ÿ'’-]*\.?|de|van|der|den|le|la|du|des|d['’])"
SAID_PERSON = re.compile(rf"\b(?:M|Mme|Mlle|Me|Dr)\.?\s+(?P<name>[A-ZÀ-Ý][\wà-ÿ'’-]*\.?(?:,?\s+(?:dit|dite)\s+[A-ZÀ-Ý][\wà-ÿ'’-]*)?"
                         rf"(?:\s+{_WORD}){{0,4}}),?\s+{_SAID}\b")
SAID_SURNAMES = re.compile(rf"\bMM\.\s+(?P<names>[A-ZÀ-Ý][^.;:\n]{{0,120}}?\s+et\s+[A-ZÀ-Ý][\wà-ÿ'’-]+),?\s+{_SAID}\b")


def rule_entities(text: str, entities: list[dict]) -> list[dict]:
    """ Names the NER misses in a fixed formula: `Le receveur, (signé) DE LANGE` (person + occupation); a shared
        plural occupation after `Tous …` (see SHARED_OCCUPATION). """
    added = []
    for m in SHARED_OCCUPATION.finditer(text):
        a, b = m.span(1)
        if not any(e["label"] in ("occupation", "corporate_position", "city", "person") and e["start"] < b and a < e["end"]
                   for e in entities):
            added.append({"label": "occupation", "text": m.group(1), "start": a, "end": b, "confidence": 1.0,
                          "rule": "shared occupation"})
    known = {parse_name(e["text"])["surname"] for e in entities if e["label"] == "person"} - {""}
    def untagged(a, b):
        return not any(e["start"] < b and a < e["end"] for e in entities + added)
    for m in SAID_PERSON.finditer(text):  # `3° M. Jean, dit Joseph Massart, susnommé`: someone named before
        a, b = m.span("name")
        if parse_name(m.group("name"))["surname"] in known and untagged(a, b):
            added.append({"label": "person", "text": m.group("name"), "start": a, "end": b, "confidence": 1.0,
                          "rule": "said person"})
    for m in SAID_SURNAMES.finditer(text):  # `représentée par MM. De Mélotte, Massart et Lhoist, susnommés`
        for x in re.finditer(r"[A-ZÀ-Ý][\wà-ÿ'’-]+(?:\s+[A-ZÀ-Ý][\wà-ÿ'’-]+)?", m.group("names")):
            a, b = m.start("names") + x.start(), m.start("names") + x.end()
            if x.group(0) not in ("MM", "M") and parse_name(x.group(0))["surname"] in known and untagged(a, b):
                added.append({"label": "person", "text": x.group(0), "start": a, "end": b, "confidence": 1.0,
                              "rule": "said person"})
    for m in RECEVEUR_SIGNED.finditer(text):
        a, b = m.span(1)
        if not any(e["label"] == "person" and e["start"] < b and a < e["end"] for e in entities):
            added.append({"label": "person", "text": m.group(1), "start": a, "end": b, "confidence": 1.0, "rule": True})
            r = re.search(r"(?i)receveur", m.group(0))
            ra, rb = m.start() + r.start(), m.start() + r.end()
            if not any(e["label"] == "occupation" and e["start"] < rb and ra < e["end"] for e in entities):
                added.append({"label": "occupation", "text": text[ra:rb], "start": ra, "end": rb, "confidence": 1.0,
                              "rule": True})
    return added


class _Span:
    """ A part of a string with the interface of a match (start(), group(0)). """
    def __init__(self, string, a, b):
        self.string, self.a, self.b = string, a, b

    def start(self):
        return self.a

    def group(self, _):
        return self.string[self.a:self.b]


def signature_entities(text: str, entities: list[dict]) -> list[dict]:
    """ The names of a `(Signé) A, B et C, notaire.` list that the NER missed (`Veuve Choisy-Eyckholt`) or tagged as an
        organisation (`A, Kelecom`): every comma / `et` separated item that looks like a name. Organisation
        entities there that are no firm are relabelled person (in place). """
    added = []
    for m in SIGNED.finditer(text):
        if re.search(r"(?i)\b(?:l[eé]|den?)\s+(?:receveur|ontvanger)\b[^.\n]{0,25}$", text[max(0, m.start() - 45):m.start()]):
            continue  # `Le receveur, (signé) Lambert`: the registration's receveur, no actor (and no `Lamberty`)
        end = text.find("\n\n", m.end())
        end = len(text) if end < 0 else end
        segment = text[m.end():end]
        cuts = [(x.start(), x.end()) for x in re.finditer(r",|;|\bet\b", segment)]
        bounds = zip([0] + [y for _, y in cuts], [x for x, _ in cuts] + [len(segment)])
        for part in (_Span(segment, x, y) for x, y in bounds):  # the items between `,` `;` `et`
            raw = part.group(0)
            found = SIGNATURE_NAME.match(raw.strip(" ."))
            if not found or re.search(r"(?i)\bnotaire\b", found.group(0)):
                continue
            name = found.group(0)
            a = m.end() + part.start() + raw.find(name)
            b = a + len(name)
            title = re.match(r"(?:Veuve|Vve|M\.|Mme|Me)\s+", name)
            if title:
                a += title.end()
            overlapping = [e for e in entities if e["start"] < b and a < e["end"] and e["label"] in
                           ("person", "organization_name")]
            persons_here = [e for e in overlapping if e["label"] == "person"]
            if persons_here:
                for e in persons_here:  # a truncated name (`J.-R` of `J.-R.-G. Nothomb`): the whole signature name
                    if a <= e["start"] and e["end"] < b and b - a <= 60:
                        e["start"], e["end"], e["text"] = a, b, text[a:b]
                continue
            for e in overlapping:
                if not is_firm(e["text"]):
                    e["label"] = "person"  # `A, Kelecom` read as an organisation
            if not overlapping:
                added.append({"label": "person", "text": text[a:b], "start": a, "end": b, "confidence": 1.0,
                              "rule": True})
    return added


# the function a signer signs in, before the name: `Le nouveau gérant: EMILE RICHARD`, `L'ancien gérant : X`
SIGN_LABEL = re.compile(r"(?i)\b(?:l[ea]s?\s+|l['’]\s*)(?P<role>[a-zéèêàçô'’ -]{3,40}?)\s*:\s*$")


def name_items(text: str, a: int, b: int, entities: list[dict]) -> list[tuple[int, int, str | None]]:
    """ A line of tagged names only, without `(Signé)`: `CARL. SIEGER.  FRITZ SIEGER.`, `J.-B. DELMOTTE. Epse
        DELMOTTE.`, `Grande Sablière de Mont-Saint-Guibert. Le nouveau gérant: EMILE RICHARD. L'ancien gérant:
        MAURICE COURTAIN.` -> [(start, end, function words before the name)]; [] if anything else stands in the
        line. A firm may open it (whom they sign for). """
    persons = sorted((e for e in entities if e["label"] == "person" and a <= e["start"] and e["end"] <= b),
                     key=lambda e: e["start"])
    if not persons:
        return []
    pos = a + len(text[a:b]) - len(text[a:b].lstrip())
    firm = next((e for e in entities if e["label"] == "organization_name" and e["start"] == pos), None)
    if firm and firm["end"] <= persons[0]["start"]:
        pos = firm["end"]
    out = []
    for e in persons:
        if e["start"] < pos:
            return []
        gap = text[pos:e["start"]]
        label = SIGN_LABEL.search(gap)
        if not NAME_RESIDUE.match(gap[:label.start()] if label else gap):
            return []
        out.append((e["start"], e["end"], label.group("role").strip() if label else None))
        pos = e["end"]
    return out if re.fullmatch(r"[\s.,;]*", text[pos:b]) else []


def signature_lines(text: str, entities: list[dict]) -> tuple[list[dict], list[tuple[int, int, str | None]]]:
    """ Short paragraphs that hold only a signature (SIGN_LINE): (names the NER missed as entities, [(start, end, role
        words)] of every signed name). A missed name must look like one (CAPS_NAME: initials or an abbreviated first
        name before a surname in capitals, or a lone surname after `Approuvé,` / `(Signé)` / `Pour extrait …`). """
    added, signed = [], []
    for para in re.finditer(r"[^\n]+", text):
        line = para.group(0)
        m = SIGN_LINE.match(line) if len(line) <= 90 and not re.search(r"\d", line) else None
        if not m:
            items = name_items(text, para.start(), para.end(), entities) \
                if len(line) <= 200 and not re.search(r"\d", line) else []
            if items and (SIGN_NEAR.search(text[para.end():para.end() + 500]) or
                          SIGN_NEAR.search(text[max(0, para.start() - 400):para.start()])):
                signed += items  # `Grande Sablière X. Le nouveau gérant: EMILE RICHARD. L'ancien gérant: …`
            continue
        names, at = m.group("names"), para.start() + m.start("names")
        found = []
        for part in re.finditer(r"[^,]+?(?=\s*(?:,|\bet\b|$))", names):
            raw = part.group(0).strip()
            if not raw or raw.lower() == "et":
                continue
            a = at + part.start() + part.group(0).find(raw)
            b = a + len(raw.rstrip("."))
            person = [e for e in entities if e["label"] == "person" and e["start"] < b and a < e["end"]]
            if person:  # the item is the name, at most with honorifics (not `MM. A et B sont réélus …`)
                e = person[0]
                residue = text[a:max(a, e["start"])] + " " + text[min(b, e["end"]):b]
                if NAME_RESIDUE.match(residue):
                    found.append((e["start"], e["end"]))
                    continue
                found = []
                break
            caps = CAPS_NAME.fullmatch(text[a:b])
            lone = caps and not re.search(r"[\s.-]", text[a:b])
            if caps and (not lone or m.group("lead").strip() or m.group("role")) and \
                    not any(NOT_NAME.match(w) for w in re.split(r"[\s.-]+", text[a:b]) if w) and \
                    not any(e["start"] < b and a < e["end"] for e in entities):
                added.append({"label": "person", "text": text[a:b], "start": a, "end": b, "confidence": 1.0,
                              "rule": "signature"})
                found.append((a, b))
            else:
                found = []
                break
        if found and not (m.group("lead").strip() or m.group("role")) and not (
                SIGN_NEAR.search(text[para.end():para.end() + 500]) or SIGN_NEAR.search(text[max(0, para.start() - 400):para.start()])):
            found = []  # a bare name line counts only among the signatures (near the closing, registration, deposit)
        added = [x for x in added if any(x["start"] == a for a, _ in found)] + [x for x in added if x["start"] < para.start()]
        if not found and not added_here(added, para):  # `CARL. SIEGER.  FRITZ SIEGER.`: names split by `.`
            items = name_items(text, para.start(), para.end(), entities)
            if items and (m.group("lead").strip() or SIGN_NEAR.search(text[para.end():para.end() + 500]) or
                          SIGN_NEAR.search(text[max(0, para.start() - 400):para.start()])):
                signed += [(x, y, role or m.group("role")) for x, y, role in items]
                continue
        signed += [(a, b, m.group("role")) for a, b in found]
    return added, signed


def added_here(added: list[dict], para) -> bool:
    return any(para.start() <= x["start"] < para.end() for x in added)


def declared_firms(text: str, entities: list[dict]) -> list[dict]:
    """ The firm the deed declares (`La firme sociale sera : A. Coucke et F. Cremmery.`, `La firme et la signature
        sociale seront : Pierre Didesse et De Lincé frères.`) where the NER tagged its partners as persons: one firm
        entity there and wherever the same name is written again (`PIERRE DIDESSE et DE LINCÉ frères.`), so the
        partners' names in it are no mentions of them. A firm named after one person (`Léon Prion`) stays a person. """
    names = []
    for m in FIRM_DECLARED.finditer(text):
        name = m.group("name").rstrip(" ,")
        if re.search(r"(?i)\s(?:et|&)\s|\bfrères\b|\bsœurs\b|\bsoeurs\b|\bfils\b", name) and \
                any(e["label"] == "person" and m.start("name") <= e["start"] < m.start("name") + len(name) for e in entities):
            names.append(name)
    for name in dict.fromkeys(names):
        for m in re.finditer(re.escape(name), text, re.IGNORECASE):
            a, b = m.span()
            inner = [e for e in entities if e["label"] in ("person", "organization_name") and a <= e["start"] and e["end"] <= b]
            if not any(e["label"] == "person" for e in inner) or \
                    any(e["label"] == "organization_name" and (e["start"], e["end"]) == (a, b) for e in inner):
                continue
            entities = sorted([e for e in entities if not any(e is x for x in inner)] +
                              [{"label": "organization_name", "text": text[a:b], "start": a, "end": b, "confidence": 1.0,
                                "rule": "declared firm"}], key=lambda e: (e["start"], -e["end"]))
    return entities


def list_gap(text: str, a: int, b: int, entities: list[dict]) -> bool:
    """ Whether text[a:b] only joins list items: punctuation, `et`, titles, list marks, and the items' own attributes
        (entities), not a clause (`a dressé le présent procès-verbal … en présence de`). """
    gap = text[a:b]
    for e in sorted((e for e in entities if a <= e["start"] and e["end"] <= b), key=lambda e: -e["start"]):
        gap = gap[:e["start"] - a] + " " + gap[e["end"] - a:]
    gap = re.sub(r"\d{1,2}\s*(?:°|º|\^\s*\{[^}]*\})|\$", " ", gap)
    gap = re.sub(r"(?i)\bd['’](?:une|autre)\s+part\b|\bde\s+(?:première|seconde|deuxième|troisième)\s+part\b", " ", gap)
    return bool(re.fullmatch(r"(?i)(?:[\s,;:.()]|\b(?:et|M|MM|Mme|Mlle|Me|demeurant|domiciliée?s?|à|au|en|de|du|rue|n°|"
                             r"nº|tous|toutes|deux|trois|quatre|l['’]un|l['’]autre|audit|aussi|également|ensemble|"
                             r"son|sa|la|le|épouse|époux|mari|qu['’]il|qu['’]elle|autorise|assistée?|autorisée?|dame|"
                             r"De\s?heer|heer|alle|allen|vier|drie|twee|wonende|te|en)\b|\d+)*", gap))


def sentence_end(gap: str) -> bool:
    """ Whether a stretch of text holds a sentence end (not after an initial or an abbreviation: `4° M. Joseph`). """
    return any(not ABBREVIATION.search(gap[max(0, m.start() - 6):m.start()])
               for m in re.finditer(r"[.!?](?=\s+[A-ZÀ-Ý])", gap))


def link(text: str, entities: list[dict], header: tuple[int, int] | None = None) -> dict:
    entities = sorted(entities, key=lambda e: (e["start"], -e["end"]))
    entities = [e for e in entities if not place_as_person(text, e, entities)]
    entities = sorted(entities + rule_entities(text, entities), key=lambda e: (e["start"], -e["end"]))
    entities = sorted(entities + signature_entities(text, entities), key=lambda e: (e["start"], -e["end"]))
    entities = sorted(entities + signature_lines(text, entities)[0], key=lambda e: (e["start"], -e["end"]))
    for m in SURNAME_FIRST.finditer(text):  # `Lambotte, Paul-Félix` -> one person `Paul-Félix Lambotte`
        a, b = m.start(1), m.end(2)
        if not any(e["label"] not in ("person", "honorific_title") and e["start"] < b and a < e["end"] for e in entities):
            entities = [e for e in entities if not (e["label"] == "person" and e["start"] < b and a < e["end"])]
            entities = sorted(entities + [{"label": "person", "text": f"{m.group(2)} {m.group(1)}", "start": a, "end": b,
                                           "confidence": 1.0, "rule": "surname first"}],
                              key=lambda e: (e["start"], -e["end"]))
    entities = declared_firms(text, entities)
    inside = set()
    for e in entities:
        tail = FIRM_TAIL.match(text[e["end"]:e["end"] + 90]) if e["label"] == "person" and id(e) not in inside else None
        if tail:  # `J.-B. Devillez et Cie`: a firm
            e["label"], e["end"] = "organization_name", e["end"] + tail.end()
            e["text"] = text[e["start"]:e["end"]]
            inside |= {id(x) for x in entities if x is not e and x["label"] in ("person", "organization_name")
                       and e["start"] <= x["start"] and x["end"] <= e["end"]}  # a partner's name inside it
    entities = [x for x in entities if id(x) not in inside]
    firms = [x for x in entities if x["label"] == "organization_name"  # not a span that runs over a party's intro
             and not re.search(r"(?i)\bsoussign|\bcompar|\breprésent|^\s*\d+\s*[.°]", x["text"])]
    # a person's name inside a firm name (`Société L. Bourlard et V. Havaux`) is part of that name, no mention of him
    entities = [x for x in entities if not (_NESTED_DROP and x["label"] == "person" and any(
        f["start"] <= x["start"] and x["end"] <= f["end"] and (f["start"], f["end"]) != (x["start"], x["end"]) for f in firms))]
    entities = [e for e in entities if not (e["label"] == "occupation" and NOT_OCCUPATION.match(e["text"].strip()))]
    entities = full_occupations(text, entities)
    secs = sections(text)
    stops = boundaries(text)
    parties = [e for e in entities if e["label"] in PARTY_TYPES
               or (e["label"] == "organization_name" and is_firm(e["text"]) and not in_header(e, header))]
    used: set[int] = set()
    records = []
    for i, p in enumerate(parties):
        nxt = parties[i + 1]["start"] if i + 1 < len(parties) else len(text)
        end = min([s for s in stops if s >= p["end"]] + [nxt])
        clause_end = end  # before the chain of attributes possibly breaks (for distinctions)
        start_floor = max([s for s in stops if s <= p["start"]] + [parties[i - 1]["end"] if i else 0])
        record = {"type": "person" if p["label"] == "person" else "organisation", "name": value(p), "title": None,
                  "gender": None, "occupation": [], "role": [], "city": None, "city_qualifier": None,
                  "street_address": None, "country": None, "shares": [], "votes": [], "security": [],
                  "share_value": []}
        used.add(id(p))
        chain_end = p["end"]  # attributes after the name must follow it through connector words only
        for e in entities:
            if id(e) in used or e is p:
                continue
            before_name = start_floor <= e["start"] and e["end"] <= p["start"] and p["start"] - e["end"] <= PRE \
                and (e["label"] == "honorific_title" or (BEFORE_NAME_GAP.match(text[e["end"]:p["start"]])
                                                         and not PRINCIPAL_AFTER.search(text[e["start"]:p["start"]])))
            in_segment = p["end"] <= e["start"] and e["end"] <= end and not (  # `…, Le président, (Signé) X`: X's
                e["label"] in ("occupation", "corporate_position")
                and re.match(r"[ \t]*[:,]?[ \t]*\(?[ \t]*sign[ée]", text[e["end"]:e["end"] + 15], re.IGNORECASE))
            if in_segment:
                if e["start"] < chain_end:  # nested in an attribute already taken (`actions` in `dix actions`)
                    pass
                elif CONNECTOR.match(text[chain_end:e["start"]]) or LONG_OCCUPATION.match(text[chain_end:e["start"]]):
                    chain_end = e["end"]
                else:
                    in_segment = False
                    end = min(end, e["start"])  # the chain is broken: nothing further belongs to the party
            if not (before_name or in_segment):
                continue
            label = e["label"]
            if before_name and label == "honorific_title":
                if text[e["end"]:p["start"]].strip():  # `M. Choisy, nommés Georges`: the title is someone else's
                    continue
                record["title"], record["gender"] = value(e), gender(e["text"])
            elif before_name and record["type"] == "organisation" and label in ("occupation", "corporate_position"):
                continue  # `directeur-gérant de la Société A. Cabany`: the position is a person's, not the firm's
            elif label in ("occupation", "corporate_position") and GENERIC_ROLE.search(text[max(0, e["start"] - 12):e["start"]]):
                continue  # `l'assemblée des actionnaires`: no one in particular
            elif label == "occupation" or (label == "corporate_position" and OUTSIDE_POSITION.match(text[e["end"]:e["end"] + 30])):
                v = value(e)
                outside = re.match(r"\s+(?:du|de\s+la|de\s+l['’])\s*[a-zà-ÿ]+(?:\s+[a-zà-ÿ]+){0,2}?(?=\s+(?:à|au|en|de|d['’])\b|\s*[,;.])",
                                   text[e["end"]:e["end"] + 60]) if label == "corporate_position" else None
                if outside:  # `directeur du collège royal (à Ath)`: the institution belongs to the occupation
                    v = {**v, "end": e["end"] + outside.end(), "text": text[e["start"]:e["end"] + outside.end()]}
                record["occupation"].append(v)
            elif label == "corporate_position":
                record["role"].append(value(e))
            elif in_segment and label == "city" and record["city"] is None:
                record["city"] = value(e)
                qualifier = city_qualifier(text, e["end"])
                record["city_qualifier"] = qualifier
            elif in_segment and label == "street_address" and record["street_address"] is None:
                record["street_address"] = value(e)
            elif in_segment and label == "country" and record["country"] is None:
                record["country"] = value(e)
            elif in_segment and label in ("quantity", "number_of_shares", "number_of_votes"):
                kind = quantity_kind(e["text"]) if label == "quantity" else label
                record["votes" if kind == "number_of_votes" else "shares"].append(value(e))
            elif in_segment and label in ("security", "share_class"):
                record["security"].append(value(e))
            elif in_segment and label in ("amount", "share_nominal_value") and \
                    money_kind(text, e["start"], e["end"]) == "share_nominal_value" and \
                    not PER_PERSON.match(text[e["end"]:e["end"] + 40]):
                record["share_value"].append(value(e))
            else:
                continue
            used.add(id(e))
        # a residence cue picks the city right after it, if the first city of the segment was something else
        for e in entities:
            # in the whole clause, also past a long occupation that broke the chain (`ingénieur au chemin de fer de
            # l'Ouest français, demeurant à Paris`)
            if e["label"] == "city" and p["end"] <= e["start"] < clause_end and RESIDENCE_CUE.search(text[max(0, e["start"] - 25):e["start"]]):
                if record["city"] is None or record["city"]["start"] != e["start"]:
                    record["city"], record["city_qualifier"] = value(e), city_qualifier(text, e["end"])
                    used.add(id(e))
                break
        if record["gender"] is None:  # `veuve Choisy`, `M^{me} veuve Choisy` (title not tagged)
            before = text[max(0, p["start"] - 12):p["start"]].split()
            # a woman's title before the name; not `épouse Gaston Haardt` (her husband's name)
            if FEMALE.match(p["text"].strip()) or (before and FEMALE.match(before[-1])
                                                   and not re.match(r"(?i)épouse|echtgenote", before[-1])):
                record["gender"] = "female"
        before = text[max(0, p["start"] - 12):p["start"]].split()
        # `Veuve GUIL. GALLER` (signature): the widow under her husband's name, not Guillaume himself
        # `Epouse PERIN-THIRY` likewise: a wife signs with her husband's surname, then her own
        record["widow_prefix"] = bool(re.match(r"(?i)(?:veuve|vve|weduwe|wwe|[ée]pouse|epse|echtgenoote?)\b", p["text"].strip())) or \
            bool(before and re.fullmatch(r"(?i)(?:veuve|vve\.?|weduwe|wwe\.?|[ée]pouse|epse|echtgenoote?)", before[-1]))
        record["section"] = section_of(secs, p["start"])
        record["anaphor"] = bool(ANAPHOR.search(text[max(0, p["start"] - 25):p["start"]]))
        record["distinctions"] = [{"text": d.group(0), "start": p["end"] + d.start(), "end": p["end"] + d.end()}
                                  for d in DISTINCTION.finditer(text[p["end"]:clause_end])]
        records.append(record)
    widow_of = {}
    for i in range(len(parties) - 1):
        gap = text[parties[i]["end"]:parties[i + 1]["start"]]
        if records[i]["type"] == "person" and records[i + 1]["type"] == "person" and len(gap) <= 250 and \
                WIDOW_OF.search(gap) and not re.search(r";|\n\n", gap):
            records[i]["married_name"] = surname_text(parties[i + 1]["text"])
            records[i]["gender"] = "female"
            widow_of[i] = i + 1
    née_of = {}  # `Mme Hubert Martin, née Gabrielle Latour`: she is Gabrielle Latour, the wife of Hubert Martin
    for i in range(len(parties) - 1):
        if records[i]["type"] == records[i + 1]["type"] == "person" and \
                re.fullmatch(r"\s*,?\s*née\s*", text[parties[i]["end"]:parties[i + 1]["start"]]) and \
                re.search(r"(?i)\b(?:Mme|Madame|la\s+dame|dame|mevrouw)\.?\s*$", text[max(0, parties[i]["start"] - 14):parties[i]["start"]]):
            records[i + 1]["title"], records[i]["title"] = records[i]["title"], None
            records[i + 1]["gender"], records[i]["gender"] = "female", "male"
            records[i + 1]["married_name"] = surname_text(parties[i]["text"])
            née_of[i + 1] = i
    share_list_roles(text, parties, records)
    for e in entities:  # a plural residence applies to the persons of the list before it that have none
        cue = PLURAL_RESIDENCE.search(text[max(0, e["start"] - 45):e["start"]]) if e["label"] == "city" else None
        if not cue:
            continue
        said = SHARED_COUNT.get(next((w for w in re.findall(r"\w+", cue.group(0).lower()) if w in SHARED_COUNT), ""))
        if not said and re.search(r"(?i)ensemble|samen", cue.group(0)):
            said = 2  # `M. X et la dame Y, son épouse, demeurant ensemble à Z`
        taken, upto = 0, e["start"]
        before = [k for k in range(len(parties)) if parties[k]["end"] <= e["start"] and records[k]["type"] == "person"]
        numbered = bool(said) and bool(before) and listed(text, parties[before[-1]]["start"])
        for k in reversed(before):
            if numbered and not listed(text, parties[k]["start"]):
                continue  # `1° De heer A, weduwenaar van vrouw B ; 2° …`: B is no item of the list
            if said and taken >= said or not (numbered or list_gap(text, parties[k]["end"], upto, entities)):
                break  # only the persons the list holds (`MM. A et B, tous deux demeurant à X`)
            upto, taken = parties[k]["start"], taken + 1
            gap = text[parties[k]["end"]:e["start"]]
            opener = re.search(rf"(?i)[.;]?\s*(?:{PLURAL_LEAD})\s+(?:demeurant|domiciliée?s)\s+(?:à|au|en)\s*$", gap)
            if said and opener and re.match(r"[.;]?\s*\n", gap[opener.start():]):
                gap = gap[:opener.start()]  # `…, chef de bureau. ⏎ Tous trois demeurant à Anvers.`: its own sentence
            if e["start"] - parties[k]["end"] > 600 or sentence_end(gap):
                break  # only the list the residence closes, not persons of an earlier sentence
            if records[k]["city"] is not None:
                if records[k]["city"]["text"] == e["text"]:
                    continue  # already this city (the last of the list, in its own chain)
                break
            records[k]["city"] = value(e)
    for e in entities:  # a shared plural occupation (`Tous trois négociants`) goes to each person of the list before
        if e.get("rule") != "shared occupation" and not (  # also the NER's own span (`Tous industriels, domiciliés`)
                e["label"] == "occupation" and re.search(r"[sx]\b", e["text"].split()[0]) and
                re.search(rf"(?i)(?:^|[\s,;]){SHARED_LEAD}\s+$", text[max(0, e["start"] - 25):e["start"]])):
            continue
        lead = re.search(rf"(?i){SHARED_LEAD}\s*$", text[max(0, e["start"] - 25):e["start"]])
        said = SHARED_COUNT.get(next((w for w in re.findall(r"\w+", lead.group(0).lower()) if w in SHARED_COUNT), "")) \
            if lead else None
        taken, upto = 0, e["start"]
        before = [k for k in range(len(parties)) if parties[k]["end"] <= e["start"] and records[k]["type"] == "person"]
        numbered = bool(before) and listed(text, parties[before[-1]]["start"])
        for k in reversed(before):
            if numbered and not listed(text, parties[k]["start"]):
                continue  # `1° De heer A, weduwenaar van vrouw B ; 2° …`: B is no item of the list
            if said and taken >= said or not (numbered or list_gap(text, parties[k]["end"], upto, entities)) or \
                    e["start"] - parties[k]["end"] > 600 or sentence_end(text[parties[k]["end"]:e["start"]]):
                break
            upto, taken = parties[k]["start"], taken + 1
            for occupation in [value(e)]:
                if occupation not in records[k]["occupation"]:
                    records[k]["occupation"].append(occupation)
    for r in records:  # the city's kind (domicile / residence / seat), street address and region
        if r["city"] is not None:
            limit = min([q["start"] for q in parties if q["start"] >= r["city"]["end"]] + [len(text)])
            place_of(text, r, limit)
    signers_role, signed, signed_at = {}, set(), {}
    for m in SIGNED.finditer(text):  # signature lists: who signs; `Les administrateurs : (Signé) A, B` -> their position
        end = text.find("\n\n", m.end())
        end = len(text) if end < 0 else end
        nxt = re.search(r"\(\s*sign|\b[Ll](?:es|e|a)\s+[a-zéèêàç-]+(?:\s+[a-zéèêàç'’-]+){0,4}\s*:", text[m.end():end])
        end = m.end() + nxt.start() if nxt else end  # `… J.-B. FROMON Le président du conseil : (Signé) L. HAQUIN`
        for k, p in enumerate(parties):
            if m.end() <= p["start"] < end:
                signed.add(k)
                signed_at.setdefault(k, m.start())
        head = SIGNERS_ROLE.search(text[max(0, m.start() - 50):m.start()])
        if not head or not re.search(r"(?i)administrat|commissaire|directeur|gérant|liquidat|membre|associé|"
                                     r"président|secrétaire", head.group(1)):
            continue
        for k, p in enumerate(parties):
            if m.end() <= p["start"] < end and records[k]["type"] == "person" and \
                    head.group(1) not in [v["text"] for v in records[k]["role"]]:
                records[k]["role"].append({"text": head.group(1)})
                signers_role[k] = head.group(1)
    for a, b, role in signature_lines(text, entities)[1]:  # signatures on lines of their own
        for k, p in enumerate(parties):
            if p["start"] < b and a < p["end"] and records[k]["type"] == "person":
                signed.add(k)
                signed_at.setdefault(k, a)
                if role and re.search(r"(?i)administrat|commissaire|directeur|gérant|liquidat|président|associé", role):
                    signers_role[k] = role
                    if role not in [v["text"] for v in records[k]["role"]]:
                        records[k]["role"].append({"text": role})
    represented = representation(text, parties, records)
    members, partner = firm_members(text, parties, records, represented)
    firm_listed: dict[int, set[int]] = {}  # firm mention -> the members it is represented by
    for i, firm in members.items():
        firm_listed.setdefault(firm, set()).add(i)
    deed = [sec for sec in secs if sec["label"] == "deed"]
    witnesses = witness_lists(text, parties, records)
    for i, r in enumerate(records):
        r["roles"] = roles_of(text, parties, records, i, represented, members, partner, deed[0], witnesses)
    for w, h in née_of.items():  # `2° Mme Stollwerck, née Marie-Louise Janssens`: the listed item is she, not her husband
        for role in records[h]["roles"]:
            if role not in ("mentioned", "relative"):
                add_role(records[w], role)
        records[w]["roles"] = [x for x in records[w]["roles"] if x not in ("mentioned", "relative")] or ["mentioned"]
        records[h]["roles"] = ["relative"]
    people = [k for k, x in enumerate(records) if x["type"] == "person"]
    for k in people:  # positions said in a clause right after the name
        nxt = parties[k + 1]["start"] if k + 1 < len(parties) else len(text)
        window = text[parties[k]["end"]:min(nxt, parties[k]["end"] + 160)]
        cut = re.search(r";|\n\n|(?<![A-Z])(?<!\bM)(?<!\bMM)\.\s", window)
        clause = window[:cut.start()] if cut else window
        if SOLE_SIGNATURE.match(clause):  # `M. Victor Havaux, préqualifié, a seul la signature sociale et le droit
            add_function(records[k], "manager", "appointed")  # d'administrer` (a modification or the statutes)
        ceases = CEASES.match(clause)
        if ceases:  # `M. Maurice Courtain cesse d'être gérant de la société; il est remplacé dans ces fonctions par M. X`
            position = position_of(ceases.group(1)) or ceases.group(1)
            add_function(records[k], position, "left")
            after = text[parties[k]["end"] + len(clause):parties[k]["end"] + len(clause) + 120]
            by = REPLACED_BY.match(after)
            if by:
                j = next((x for x in people if x > k and parties[x]["start"] - (parties[k]["end"] + len(clause)) <= by.end() + 5
                          and parties[x]["start"] >= parties[k]["end"] + len(clause)), None)
                if j is not None:
                    add_function(records[j], position, "appointed")
        adjoined = ADJOINED.match(clause)
        if adjoined:  # `M. X lui est adjoint, …, comme directeur des exploitations`
            add_function(records[k], position_of(adjoined.group(1)) or adjoined.group(1), "appointed")
        capacity = IN_CAPACITY.match(clause)
        if capacity and position_of(capacity.group(1)):  # `M. X, de son côté, en sa qualité de directeur`
            add_function(records[k], position_of(capacity.group(1)), "in office")
        joins = AS_PARTNER.match(clause)
        if joins:  # `M. X sera intéressé dans ladite firme … à titre d'associé en nom collectif`
            kind = "limited partner" if re.match(r"(?i)commanditaire", joins.group(1) or "") else "partner"
            add_function(records[k], kind, "appointed" if re.search(
                r"(?i)\b(?:sera|seront|devient|deviennent|entre|entrent|est\s+admis|sont\s+admis|à\s+partir)\b",
                clause[:joins.end()]) else "in office")
        status = PARTNER_STATUS.search(clause)  # `M. X, demeurant …, associé indéfiniment responsable`, `Mlle Y, …,
        if status and not re.search(r"(?i)\bsociété\s+en\s+commandite\s*$", clause[:status.start()]) and \
                not re.search(r"(?i)\b(?:re)?devenir\b|\bpourr|\bdroit\s+de\b", clause[:status.start()]):  # commanditaire`
            add_function(records[k], "limited partner" if re.search(r"(?i)commanditaire\b", status.group(0)) else "partner",
                         "in office")
    for m in LAST_N.finditer(text):  # `ces trois derniers simples associés commanditaires`: the persons listed before
        count = SHARED_COUNT[m.group(1).lower()]
        before = [k for k in people if parties[k]["end"] <= m.start() and m.start() - parties[k]["end"] <= 600]
        item = lambda k: listed(text, parties[k]["start"]) or re.search(
            r"(?:^|\n)[ \t]*(?:(?:M|MM|Mme|Mlle)\.?\s*)?$", text[max(0, parties[k]["start"] - 12):parties[k]["start"]])
        if before and not (item(before[-1]) and "\n\n" not in text[parties[before[-1]]["end"]:m.start()]):
            continue  # the phrase must close the list (`… et 3° M. Edmond Latour, avocat, …, ces trois derniers …`)
        before = [k for k in before if item(k)]
        if len(before) >= count:
            kind = "limited partner" if re.match(r"(?i)comman-?\s*ditaire", m.group(2)) else "partner"
            for k in before[-count:]:
                add_function(records[k], kind, "in office")
    for i, r in enumerate(records):  # the arbitrators of an award: `Les arbitres, (Signé) CH. WYBO. (Signé) ALEX. BYL.`,
        if r["type"] != "person":  # `M. X, arbitre`
            continue
        start, end = parties[i]["start"], parties[i]["end"]
        head = list(ARBITERS_HEAD.finditer(text, max(0, start - 160), start))
        if (head and not re.search(r"(?i)\benregistr|\bgeregistreerd|\n\n(?![ \t]*\(?\s*sign)", text[head[-1].end():start])) \
                or ARBITER_AFTER.match(text[end:end + 40]):
            add_role(r, "arbitrator")
            r["roles"] = [x for x in r["roles"] if x != "mentioned"]
    for i, r in enumerate(records):  # `M. Hyacinthe Grodent, propriétaire, …, ici présent et intervenant`: a party
        if r["type"] != "person":
            continue
        nxt = parties[i + 1]["start"] if i + 1 < len(parties) else len(text)
        window = text[parties[i]["end"]:min(nxt, parties[i]["end"] + 220)]
        cut = re.search(r";|\n\n|(?<![A-Z])(?<!\bM)\.\s", window)
        if INTERVENING.search(window[:cut.start()] if cut else window):
            add_role(r, "party")
            r["roles"] = [x for x in r["roles"] if x != "mentioned"]
    for i in range(1, len(records)):  # `Jean Sleyp et Victor Coenraets`, `M. X, …, et M. Y`: joined to a party
        gap = text[parties[i - 1]["end"]:parties[i]["start"]]
        if "party" in records[i - 1]["roles"] and "party" not in records[i]["roles"] and \
                records[i]["type"] == records[i - 1]["type"] and JOINED.search(gap) and len(gap) <= 250 and \
                not re.search(r";|\n\n(?![ \t]*(?:\d|M\.|Mme|Mlle))", gap) and not sentence_end(gap) and \
                not ({"witness", "notary", "official"} & set(records[i]["roles"])) and i not in represented.values():
            records[i]["roles"] = [x for x in records[i]["roles"] if x != "mentioned"] + ["party"]
    for i in agreeing(text, parties, records, deed[0]):  # `Le sieur X, gérant, et …, sont convenus de ce qui suit`
        records[i]["roles"] = [x for x in records[i]["roles"] if x != "mentioned"] + ["party"]
    for i in constituting(text, parties, records, deed[0]):  # the subjects of `ont déclaré avoir constitué`
        records[i]["roles"] = [x for x in records[i]["roles"] if x != "mentioned"] + ["party"]
    for target, rep in represented.items():  # the principal of a listed comparant is a party too
        if "party" in records[rep]["roles"] and records[target]["type"] == "person":
            add_role(records[target], "party")
    deed_text = "".join(text[sec["start"]:sec["end"]] for sec in deed)
    founding = bool(FOUNDING.search(deed_text))
    for r in records:
        if founding and "party" in r["roles"]:
            r["roles"].append("founder")
    for i, role in appointments(text, entities, parties).items():
        add_role(records[i], role)
        add_function(records[i], role, "appointed")
    for i in liquidators(text, parties, records, deed):
        add_role(records[i], "liquidator")
        add_function(records[i], "liquidator", "appointed")
    for i in contributors(text, parties, records, deed):
        add_role(records[i], "contributor")
    for i, role in inline_appointments(text, parties, records).items():
        add_role(records[i], role)
        add_function(records[i], role.removeprefix("former "), "left" if role.startswith("former ") else "appointed")
    heading_role = {"administrat": "administrator", "commissaire": "auditor", "directeur": "director",
                    "gérant": "manager", "liquidat": "liquidator"}
    for k, word in signers_role.items():  # `Les administrateurs : (Signé) …`: serving administrators
        role = next((v for w, v in heading_role.items() if word.lower().startswith(w)), None)
        if role:
            add_role(records[k], role)
    for k in signed | set(signers_role):  # who signs (`Pour extrait conforme : Le directeur-gérant, (Signé) X`)
        if records[k]["type"] == "person":
            add_role(records[k], "signatory")
            # signing as such: `Les administrateurs : (Signé) …`, `Le directeur-gérant, (Signé) X` -> in office, in
            # the deed's company or in the firm named right before (`Banque de Commerce, société anonyme. Le
            # président du conseil, (Signé) X`); none for a firm that is no actor
            of = signing_for(text, signed_at.get(k, parties[k]["start"]), parties, records, entities, header)
            for words in [signers_role.get(k, "")] + [v["text"] for v in records[k]["role"]]:
                position = position_of(words)
                if position and position != "partner" and of != -1:  # `L'ancien gérant: X` signs as the one who left
                    add_function(records[k], position,
                                 "left" if re.match(r"(?i)(?:ancien|ex-|oud-?|gewezen)", words) else "in office", of)
    for m in RESIGNS.finditer(text):  # `le gérant … donnant sa démission`: who holds that position in the deed
        position = position_of(m.group(1))
        k = next((k for k in reversed(range(len(parties))) if parties[k]["end"] <= m.start()
                  and records[k]["type"] == "person" and any(position_of(v["text"]) == position
                                                             for v in records[k]["role"])), None)
        if k is not None and position:
            add_function(records[k], position, "left")
    from src.processors.text_processor.structure.acts import sentences as _sentences
    for k, r in enumerate(records):  # `M. Léonard Poncelet, gérant de la société`: in office in the deed's company
        if r["type"] != "person":
            continue
        held = {f[0] for f in r.get("functions", [])}
        for v in r["role"]:
            position = position_of(v["text"])
            after = text[v["end"]:v["end"] + 50] if "end" in v else ""
            own_firm = OWN_FIRM_AFTER.match(text[v["end"]:v["end"] + 160]) if "end" in v else None
            if own_firm and not (header and re.sub(r"\s+", " ", own_firm.group(1)).strip().lower() in
                                 re.sub(r"\s+", " ", text[header[0]:header[1]]).lower()):
                own_firm = None  # the deed's company is the one of its title, not `directeur général de la Société
                # anonyme métallurgique de Sambre-et-Moselle` (another firm)
            if not (position and position not in held and "end" in v and (OWN_POSITION_AFTER.match(after) or own_firm)
                    and BARE_POSITION.fullmatch(v["text"].strip()) and v["start"] > parties[k]["start"]
                    and position not in ("accountant", "proxy holder")):
                continue
            if k in members:  # listed under a firm (`ici représentée par : A. M. X, …, associé et gérant`): its position
                add_function(r, position, "in office", members[k])
                held.add(position)
                continue
            x, y = next(((x, y) for x, y in _sentences(text, max(0, v["start"] - 400), min(len(text), v["end"] + 300))
                         if x <= v["start"] < y), (v["start"], v["end"]))
            lead = text[max(0, x - 60):x]  # `Sont réélus : M. X, administrateur, et M. Y, commissaire.`
            sentence = (lead if lead.rstrip().endswith(":") else "") + text[x:y]
            # `…, administrateurs sortants; MM. C et D, commissaires sortants, sont réélus`: the verb after the `;`
            ahead = re.split(r"(?<![A-ZÀ-Ý])\.\s|\n\n", text[v["end"]:v["end"] + 250], maxsplit=1)[0]
            if re.search(r"(?i)respectiv", sentence):
                continue  # `… MM. A et B, administrateur et commissaire, à leurs fonctions respectives`
            active = ACTIVE_VERB.search(text, x, parties[k]["start"]) if x < parties[k]["start"] else None
            if (PASSIVE_APPOINTED.search(sentence) or PASSIVE_APPOINTED.search(ahead) or active) and \
                    not re.search(r"(?i)en\s+remplacement\s+de", sentence):
                change = "appointed"  # `Sont réélus : M. X, administrateur`, `MM. A et B, commissaires sortants, sont réélus`
            elif re.search(r"(?i)sortants?|démissionnaires?", v["text"] + " " + after[:20]):
                change = "left"  # `de ne pas pourvoir au remplacement de M. Mouvet, commissaire sortant`
            else:
                change = "in office"
            add_function(r, position, change)
            held.add(position)
    for m in MANAGES.finditer(text):  # `MM. A et B continueront à gérer … pour la société`: the persons before the verb
        x = max([0] + [k.end() for k in re.finditer(r"[.;:]\s|\n\n", text[max(0, m.start() - 250):m.start()])])
        x += max(0, m.start() - 250)
        for k in range(len(parties)):
            if x <= parties[k]["start"] < m.start() and records[k]["type"] == "person" and \
                    not re.search(r"(?i)\b(?:de|du|par)\s*(?:M\.|MM\.)?\s*$", text[max(0, parties[k]["start"] - 8):parties[k]["start"]]):
                add_function(records[k], "manager", "in office" if re.match(r"(?i)contin", m.group(0)) else "appointed")
    for m in AS_POSITION.finditer(text):  # `dat Constant Vandenberghe er gebruik zal van maken als bestuurder`
        position = position_of(m.group(1))
        k = next((k for k in reversed(range(len(parties))) if parties[k]["end"] <= m.start()
                  and m.start() - parties[k]["end"] <= 80 and records[k]["type"] == "person"
                  and not re.search(r"[.;]|\n\n", text[parties[k]["end"]:m.start()])), None)
        if position and k is not None:
            add_function(records[k], position, "appointed")
    for pattern, role in ((PARTNER_OUT, "retiring partner"), (PARTNER_IN, "incoming partner")):
        for m in pattern.finditer(text):  # the subject: the last person before it in the same clause
            k = next((k for k in reversed(range(len(parties))) if parties[k]["end"] <= m.start()
                      and records[k]["type"] == "person"), None)
            if k is not None and not sentence_end(text[parties[k]["end"]:m.start()]) and \
                    not re.search(r"[;]|\bet\s+(?:M|MM)\.", text[parties[k]["end"]:m.start()]):
                add_role(records[k], role)
                add_function(records[k], "partner", "left" if role.startswith("retiring") else "appointed")
    for i, kind in partner.items():  # `Tous associés commanditaires de ladite firme`: partners of the firm
        add_function(records[i], kind, "in office", members[i])
    kin = kinship(text, parties, records, represented) + [(w, "wife", h) for w, h in née_of.items()]
    for m in HEIRS.finditer(text):  # `Mme Marie Gheude, veuve de M. Henri Latour, laissant pour seuls héritiers : 1° …`
        people_ = [k for k, x in enumerate(records) if x["type"] == "person"]
        dead = next((k for k in reversed(people_) if parties[k]["end"] <= m.start()), None)
        if dead is not None and m.start() - parties[dead]["end"] > 200:
            dead = None
        dead = next((w for w, h in widow_of.items() if h == dead), dead)  # the widow, not her late husband
        stop = re.search(r"(?<![A-Z])(?<!\bM)(?<!\bMM)(?<!\bMme)\.\s|\n\n", text[m.end():m.end() + 800])
        end = m.end() + (stop.start() if stop else 800)
        for k in people_:
            if dead is not None and m.end() <= parties[k]["start"] < end and k not in née_of.values() and k != dead:
                kin.append((k, "heir", dead))
    guardianship = [(g, c) for g, r, c in kin if r == "guardian"]
    kin = [x for x in kin if x[1] != "guardian"]
    for i, relation, j in kin:  # `Mme Sidonie Martin, épouse J.-B. Delmotte, commerçante, domiciliée à Anvers`: what
        # follows the husband's name in apposition is hers
        gap = text[parties[i]["end"]:parties[j]["start"]]
        if relation == "wife" and re.search(r"(?i)\b(?:épouse|epouse|epse|ép\.)\s*$", gap):
            for field in ("occupation",):
                if records[j][field] and not records[i][field]:
                    records[i][field], records[j][field] = records[j][field], []
            if records[j].get("city") and not records[i].get("city"):
                records[i]["city"], records[j]["city"] = records[j]["city"], None
    for i, relation, j in kin:  # a wife's married name (her husband's surname): `Epouse PERIN-THIRY` signs as her
        if relation in ("wife", "widow") and records[i]["type"] == "person" and not records[i].get("married_name"):
            records[i]["married_name"] = surname_text(parties[j]["text"])
            records[i]["wife_alias"] = True  # only `Epouse X-Y` joins her, not a bare `X-Y` (her husband's name)
    for i, _, j in kin + [(w, "widow", h) for w, h in widow_of.items()]:  # a person named only as someone's relative
        for k in (i, j):  # (the minors of a guardian, a late husband: `Mme X, veuve de M. Henri Latour`)
            if records[k]["roles"] == ["mentioned"]:
                records[k]["roles"] = ["relative"]
    for g, c in guardianship:  # `… agissant comme tutrice de ses enfants mineurs A, B, C`: the minors are parties,
        represented.setdefault(c, g)  # represented by their guardian
        add_role(records[g], "representative")
        if "party" in records[g]["roles"]:
            for role in ["party"] + (["founder"] if "founder" in records[g]["roles"] else []):
                add_role(records[c], role)
            records[c]["roles"] = [x for x in records[c]["roles"] if x != "relative"]
    for i, firm in members.items():  # the persons listed under `La Société X, ici représentée par :` act for it
        if firm_listed.get(firm) and i in firm_listed[firm]:
            add_role(records[i], "representative")
    holdings = []  # (mention, securities text, firm mention or name)
    for i, p in enumerate(parties):
        if records[i]["type"] != "person":
            continue
        nxt = parties[i + 1]["start"] if i + 1 < len(parties) else len(text)
        window = text[p["end"]:min(nxt + 120, len(text))]
        stop = re.search(r"[.;]\s|\n\n", window)
        m = HOLDING.search(window[:stop.start()] if stop else window)
        if m:
            at = p["end"] + m.end()
            firm = next((k for k in range(i + 1, len(parties)) if records[k]["type"] == "organisation"
                         and 0 <= parties[k]["start"] - at <= 40), None)
            name = re.match(r"[^,;\n]+", text[at:at + 120]).group(0).strip(" .")
            if firm is None:  # the firm named but not tagged: the same firm as a party of the deed?
                from src.processors.text_processor.structure.merge import firm_key
                firm = next((k for k, r in enumerate(records) if r["type"] == "organisation"
                             and firm_key(r["name"]["text"]) == firm_key(name)), None)
            holdings.append((i, m.group(1).strip(), firm if firm is not None else name))
    positions = firm_positions(text, parties, records, entities, members)
    persons, index = merge_parties(records)
    for i, j in represented.items():  # mention links -> person links
        persons[index[i]].setdefault("represented_by", [])
        persons[index[j]].setdefault("represents", [])
        if index[j] not in persons[index[i]]["represented_by"]:
            persons[index[i]]["represented_by"].append(index[j])
        if index[i] not in persons[index[j]]["represents"]:
            persons[index[j]]["represents"].append(index[i])
    for i, firm in members.items():
        persons[index[i]].setdefault("member_of", [])
        if index[firm] not in persons[index[i]]["member_of"]:
            persons[index[i]]["member_of"].append(index[firm])
        persons[index[firm]].setdefault("represented_by", [])  # `ici représentée par : A. M. X ; B. M. Y`
        persons[index[i]].setdefault("represents", [])
        if index[i] not in persons[index[firm]]["represented_by"]:
            persons[index[firm]]["represented_by"].append(index[i])
        if index[firm] not in persons[index[i]]["represents"]:
            persons[index[i]]["represents"].append(index[firm])
    for i, relation, j in kin:  # mention i is the <relation> of mention j
        entry = {"relation": relation, "of": index[j]}
        if index[i] != index[j] and entry not in persons[index[i]].setdefault("relatives", []):
            persons[index[i]]["relatives"].append(entry)
    for i, security, firm in holdings:  # securities held in another company
        entry = {"security": security, "of": index[firm] if isinstance(firm, int) else firm}
        if entry not in persons[index[i]].setdefault("holdings", []):
            persons[index[i]]["holdings"].append(entry)
    functions = [(i, position_of(position) or position, "in office", j) for i, position, j in positions]
    functions += [(i, position, change, of) for i, r in enumerate(records) for position, change, of in r.get("functions", [])]
    for i, position, change, j in sorted(functions, key=lambda f: parties[f[0]]["start"]):
        # mention i: a position in firm j (None: the deed's company), appointed / left / in office
        entry = {"position": position, "of": "company" if j is None else index[j], "change": change}
        if entry not in persons[index[i]].setdefault("positions", []):
            persons[index[i]]["positions"].append(entry)
    for i, j in widow_of.items():
        persons[index[i]].setdefault("widow_of", [])
        if index[j] not in persons[index[i]]["widow_of"]:
            persons[index[i]]["widow_of"].append(index[j])
    for person in persons:  # `relative` only for who takes no other part in the deed (the kinship is in relatives)
        if len(person.get("roles", [])) > 1:
            person["roles"] = [x for x in person["roles"] if x != "relative"]
    for person in persons:  # the sections a person appears in, the deed first
        labels = {r["section"] for r in records if any(m is r["name"] or m == r["name"] for m in person["mentions"])}
        person["sections"] = sorted(labels, key=lambda x: (x != "deed", x))
    for k, person in enumerate(persons):
        person["id"] = k
        for field in ("represented_by", "represents", "member_of", "widow_of"):
            person.setdefault(field, [])
    company = company_record(text, entities, header, used)
    unlinked = [value(e) | {"label": e["label"]} for e in entities if id(e) not in used]
    return {"company": company, "persons": persons, "mentions": records, "index": index, "unlinked": unlinked,
            "sections": secs, "entities": entities}


LIST_ITEM = re.compile(r"(?:(?:^|\n|;)\s*(?:\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?|\.)|[A-Z]\.)|"
                       # `… courtier de navires et 3° M. Lionel M. Rosenthal`, `D'autre part : 1° M. Hubert Martin`
                       r"(?:,?\s+et|:)\s*\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?))[\s$]*"
                       r"(?:(?:M|MM|Mme|Mlle|Me|Dr|M\^\{me\})\.?\s*|(?i:la|le)\s+(?:(?i:dame|demoiselle)\s+)?|(?:Dame|Demoiselle|Madame|Monsieur|Sieur|"
                       r"Mijnheer|Mevrouw|Juffrouw|Jufvrouw|Den\s+heer|De\s*heer)\s+)?$")


def listed(text: str, start: int) -> bool:
    """ Whether a name opens a list item (`2° M. X`, `A. M. Y`, OCR `5 ^{o} $ M. Z`). """
    return bool(LIST_ITEM.search(text[max(0, start - 70):start]))


def representation(text: str, parties: list[dict], records: list[dict] | None = None) -> dict[int, int]:
    """ mention index -> index of the mention that represents it: `X, …, ici représenté par M. Y`. The phrase must
        sit right before the representative (<= 200 chars, no sentence end), not introduce a list (`représentée par
        :`), and its agreement picks the represented: `représentée` the nearest woman or firm before it (`Mme X, …
        tutrice de ses enfants A, B, C, ici représentée par M. Y`), `représenté` the nearest man. """
    out = {}
    for i in range(len(parties) - 1):
        gap = text[parties[i]["end"]:parties[i + 1]["start"]]
        m = REPRESENTED.search(gap)
        if not m or len(gap) > 200 or re.search(r"[.!?]\s+[A-ZÀ-Ý]", gap[:m.start()]) or \
                re.match(r"\s*:", gap[m.end():]):
            continue
        feminine = bool(re.match(r"(?i)représentées?", m.group(0)))
        target = i
        if records is not None and feminine:
            for k in range(i, max(-1, i - 8), -1):
                if records[k]["type"] == "organisation" or records[k].get("gender") == "female":
                    target = k
                    break
        out[target] = i + 1
    for i in range(len(parties) - 1):  # `M. X, …, au nom et comme mandataire de M. Y`: Y represented by X
        gap = text[parties[i]["end"]:parties[i + 1]["start"]]
        # (`2° M. Amédée Courty, …; Ce dernier agissant : A. En nom personnel ; B. …, au nom et comme mandataire de
        # M. Gustave Robert`)
        # the item goes on after a period: `…, rue André-Dumont. Agissant tant en son nom personnel qu'en celui …`
        clause = re.sub(r"\.(\s+)(?=(?:Agissant|Ce\s+dernier|Cette\s+dernière|Lequel|Laquelle)\b)", r",\1", gap)
        if len(gap) <= 400 and REPRESENTS.search(gap) and not sentence_end(clause) and i + 1 not in out:
            out[i + 1] = i
    return out


# `a seul la signature sociale`, `aura la signature sociale et la gestion`: the one who manages the firm
SOLE_SIGNATURE = re.compile(r"(?i)^[^.;]{0,60}?\b(?:a|aura|aura\s+seul|a\s+seul)\s+(?:seul\s+)?(?:la\s+)?signature\s+sociale\b")
# `cesse d'être gérant`, `cesse ses fonctions d'administrateur`
CEASES = re.compile(r"(?i)^[^.;]{0,40}?\bcesse(?:nt)?\s+(?:d['’]être|ses\s+fonctions\s+d[e'’]|les\s+fonctions\s+d[e'’])\s*"
                    r"((?:gérant|administrateur|directeur|commissaire|liquidateur|associé)\w*)")
# `; il est remplacé dans ces fonctions par M. Emile Richard`
REPLACED_BY = re.compile(r"(?i)^\s*[;,]?\s*(?:et\s+)?(?:il|elle)\s+est\s+remplacée?\s+(?:dans\s+(?:ces|ses)\s+fonctions\s+)?par\s+"
                         r"(?:M|MM|Mme|Mlle)?\.?\s*")
# `M. Maurice Courtain lui est adjoint, sous sa surveillance …, comme directeur des exploitations`: appointed
ADJOINED = re.compile(r"(?i)^[^.;]{0,30}?\b(?:lui|leur)\s+(?:est|sont)\s+adjointe?s?\b[^.;]{0,140}?\b(?:comme|en\s+qualité\s+"
                      r"d[e'’])\s*((?:directeur|gérant|administrateur|commissaire|liquidateur|secrétaire)\w*)")
# `M. Maurice Courtain, de son côté, en sa qualité de directeur des exploitations`: in office
IN_CAPACITY = re.compile(r"(?i)^[^.;]{0,40}?\ben\s+(?:sa|leur)\s+qualité\s+d[e'’]\s*"
                         r"((?:directeur|gérant|administrateur|commissaire|liquidateur|président|secrétaire)\w*)")
# who agree on the deed's provisions: `Le sieur Maurice Courtain, gérant, et tous les autres associés, …, voulant
# modifier leur contrat social, sont convenus de ce qui suit`
AGREED = re.compile(r"(?i)\b(?:sont|se\s+sont)\s+convenue?s\b|\bont\s+(?:convenu|arrêté|stipulé)\s+(?:ce\s+qui\s+suit|"
                    r"les\s+(?:modifications|conventions|dispositions))|\bconviennent\s+de\s+ce\s+qui\s+suit\b")
# a partner's status in the list of parties: `associé indéfiniment responsable` (a general partner), `commanditaire`
PARTNER_STATUS = re.compile(r"(?i)\bassociée?\s+(?:commandité\s+)?(?:indéfiniment|solidairement)\s+respon|"
                            r"(?:^|,)\s*(?:associée?\s+)?commanditaire\b(?!\s+de\s+la\s+firme)|"
                            r"(?:^|,)\s*(?:seul\s+)?(?:associée?\s+)?commandité\b")  # in apposition (`M. X, seul commandité`)
# `M. L.-M. Rosenthal sera intéressé dans ladite firme … à titre d'associé en nom collectif`: a partner (who joins)
AS_PARTNER = re.compile(r"(?i)^[^.;]{0,120}?\bà\s+titre\s+d['’]\s*associ\w*(?:\s+(en\s+nom\s+collectif|solidaire|commandité|"
                        r"commanditaire))?")
# `1° M. A ; 2° M. B ; 3° M. C, ces trois derniers simples associés commanditaires`: the persons just listed
LAST_N = re.compile(r"(?i)\b(?:ces|les)\s+(deux|trois|quatre|cinq|six)\s+derniers\s*,?\s*(?:simples\s+)?(?:associés\s+)?"
                    r"(comman-?\s*ditaires|commandités|associés\s+en\s+nom\s+collectif|associés\s+solidaires)\b")
# `laissant pour seuls héritiers : 1° …`: the heirs of the person who died
HEIRS = re.compile(r"(?i)\b(?:laissant|laisse|a\s+laissé)\s+(?:pour|comme)\s+(?:seule?s?\s+|uniques?\s+)?(?:et\s+uniques?\s+)?"
                   r"(?:héritiers?|héritières?|ayants?\s+droit)\b")
# who the deed declares its firm: `La firme sociale sera : A. Coucke et F. Cremmery.`, `sous la raison sociale : X`
FIRM_DECLARED = re.compile(r"(?i)\b(?:firme|raison\s+sociale|raison\s+de\s+commerce)(?:\s+et\s+(?:la\s+)?signature)?"
                           r"(?:\s+sociales?)?\s*(?:sera|seront|est|portera)?\s*:?\s*[«\"“]?\s*"
                           r"(?P<name>(?-i:[A-ZÀ-Ý])(?:[^.;»”\"\n:]|(?<=\b[A-ZÀ-Ý])\.|(?<=\bCie)\.(?=\s*[,»”]))"
                           r"{2,90}?)(?=\s*[»”\"]|(?<!\b[A-ZÀ-Ý])\.(?:\s|$)|;|\n|,\s+(?:à|dont|ayant|avec|au|successeurs?|ci-devant|anciennement)\b)")
# the arbitrators who made an award (they sign its extract): a heading before the signatures, or `X, arbitre`
ARBITERS_HEAD = re.compile(r"(?i)\b(?:les\s+|l['’])?arbitres?\s*[,:]?\s*(?=\n|\(\s*sign)|\bde\s+scheidsrechters?\s*[,:]?\s*(?=\n|\()")
ARBITER_AFTER = re.compile(r"(?i)^\s*,\s*(?:[a-zà-ÿ-]+\s*,\s*)?(?:arbitre|scheidsrechter)s?\b")
# who joins the deed as a party after it was drawn up: `ici présent et intervenant`, `intervenant aux présentes`
INTERVENING = re.compile(r"(?i)\b(?:ici\s+)?(?:présente?s?\s+et\s+)?intervenante?s?\b|\bintervien(?:t|nent)\s+aux\s+présentes|"
                         r"\btusschenkom(?:st|ende)\b")
# `Ladite société ici représentée par MM. …`: the firm just named acts through the persons listed after it
FIRM_REPRESENTED = re.compile(r"(?i)\b(?:ladite|la|cette|dite)\s+(?:société|firme|maison|association)\s+"
                              r"(?:est\s+)?(?:ici\s+)?représentée\s+par\s+")


def firm_members(text, parties, records, represented) -> tuple[dict[int, int], dict[int, str]]:
    """ The persons listed under a firm (`1° La Société … représentée par : A. M. X … ; B. M. Y …`) until the next
        top-level list number: mention -> firm mention; and those called partners (`Tous associés … de ladite
        firme`). Representatives of someone else are not members. """
    members, partners = {}, {}
    representatives = set(represented.values())
    for i, p in enumerate(parties):
        if records[i]["type"] != "organisation":
            continue
        intro = re.search(r"(?i)représentée?s?\s+par\s*:", text[p["end"]:p["end"] + 600])
        if not intro:  # `…, Banque Dubois, constituée par acte … Ladite société ici représentée par MM. A, B et C,
            # susnommés, trois de ses gérants et associés commandités`: the firm's representatives, with their positions
            said_firm = FIRM_REPRESENTED.search(text[p["end"]:p["end"] + 900])
            nxt_firm = next((parties[k]["start"] for k in range(i + 1, len(parties))
                             if records[k]["type"] == "organisation"), len(text))
            if said_firm and p["end"] + said_firm.start() < nxt_firm:
                a = p["end"] + said_firm.end()
                stop = re.search(r"(?<!\bM)(?<!\bMM)(?<![A-Z])\.\s|;|\n\n|\bet\s*\n", text[a:a + 400])
                b = a + (stop.start() if stop else 400)
                group = [j for j in range(i + 1, len(parties)) if a <= parties[j]["start"] < b
                         and records[j]["type"] == "person"]
                clause = text[a:b]
                for j in group:
                    members[j] = i
                    for word, position in (("gérant", "manager"), ("administrateur", "administrator"),
                                           ("liquidateur", "liquidator"),
                                           (r"associés?\s+commandités?", "partner"),
                                           (r"associés?\s+commanditaires?", "limited partner")):
                        if re.search(rf"(?i)\b{word}", clause):
                            add_function(records[j], position, "in office", i)
            continue
        nxt = p["end"] + intro.end()
        top = TOP_LEVEL.search(text, nxt)
        end = top.start() if top else len(text)
        block = [j for j in range(i + 1, len(parties)) if parties[j]["start"] < end and records[j]["type"] == "person"
                 and j not in representatives and listed(text, parties[j]["start"])]  # the listed partners only
        said = re.search(r"(?i)\bassociés?\b", text[nxt:end])
        limited = re.search(r"(?i)\bassociés?\s+commanditaires?\b", text[nxt:end])
        for j in block:
            members[j] = i
            own = " ".join(v["text"] for v in records[j]["role"])  # `associé et gérant`: a general partner
            if said:
                partners[j] = "limited partner" if limited and position_of(own) not in ("partner", "manager") \
                    else "partner"
    return members, partners


def kinship(text, parties, records, represented) -> list[tuple[int, str, int]]:
    """ (i, relation, j): mention i is the <relation> of mention j.
        `X, … représenté par M. Y, son fils` (Y son of X), `donner procuration à son beau-frère M. Y` (Y brother-in-law
        of the comparant before), `Mme X, … tutrice de ses enfants mineurs, issus de son mariage avec ledit M. Z,
        nommés A, B et C` (A, B, C children of X and of Z; X their guardian). """
    out = []
    people = [i for i, r in enumerate(records) if r["type"] == "person"]

    def before(i, span=700):
        return next((k for k in reversed(people) if k < i and parties[i]["start"] - parties[k]["end"] <= span), None)

    for i in people:
        p = parties[i]
        after = KIN_AFTER.match(text[p["end"]:p["end"] + 70])
        if after and re.search(r"[.;]|\n\n", text[p["end"]:p["end"] + after.start(1)]):
            after = None
        ahead = KIN_BEFORE.search(text[max(0, p["start"] - 40):p["start"]])
        word = (after or ahead)
        if not word:
            continue
        relation = KIN.get(word.group(1).lower().replace("oe", "œ"), KIN.get(word.group(1).lower()))
        target = next((k for k, j in represented.items() if j == i), None) if after else None
        target = target if target is not None else before(i)
        if relation and target is not None:
            out.append((i, relation, target))
    for i, j in zip(people, people[1:]):  # `X, …, épouse de M. Y` (in one clause)
        gap = text[parties[i]["end"]:parties[j]["start"]]
        spouse = SPOUSE_OF.search(gap) if len(gap) <= 250 and not re.search(r";|\n\n", gap) else None
        if spouse and not re.search(r"(?i)\b(?:son|sa|zijn|zijne|haar|hare|haren)\s*$", gap[:spouse.start()]):
            out.append((i, KIN.get(spouse.group(1).lower(), "spouse"), j))
    for m in re.finditer(r"(?i)tut(?:rice|eur)\s+de\s+(?:ses|leurs)\s+enfants(?:\s+mineurs)?", text):
        sex = "female" if re.match(r"(?i)tutrice", m.group(0)) else "male"
        earlier = [k for k in reversed(people) if parties[k]["end"] <= m.start() and m.start() - parties[k]["end"] <= 400]
        guardian = next((k for k in earlier if records[k].get("gender") == sex), earlier[0] if earlier else None)
        tail = text[m.end():m.end() + 400]
        father = None
        marriage = re.search(r"(?i)issus?\s+de\s+(?:son|leur)\s+mariage\s+avec", tail)
        named = re.search(r"(?i)\bnommés?\b", tail)
        if not named:
            continue
        if marriage:  # the husband is named between `mariage avec` and `nommés` (else: the widow's late husband)
            father = next((k for k in people if m.end() + marriage.end() <= parties[k]["start"] < m.end() + named.start()),
                          None)
        start = m.end() + named.end()
        children = []
        for k in people:
            if parties[k]["start"] < start:
                continue
            gap = text[(parties[children[-1]]["end"] if children else start):parties[k]["start"]]
            if not re.fullmatch(r"\s*(?:[,;:]|et)?\s*(?:et\s+)?(?:(?:M|Mlle|Mme)\.?\s*)?", gap):
                break
            children.append(k)
        if father is None and marriage and guardian is not None:
            husband = text[parties[guardian]["end"]:m.start()]
            late = WIDOW_OF.search(husband) or re.search(r"(?i)veuve\s+de", husband)
            if late:
                father = next((k for k in people if parties[guardian]["end"] + late.end() <= parties[k]["start"] < m.start()), None)
        for c in children:
            if guardian is not None:  # the guardian (`tutrice`) represents the minors: see link()
                out += [(c, "child", guardian), (guardian, "guardian", c)]
            if father is not None and father != c:
                out.append((c, "child", father))
    # each relation once, on the dependent person: `M. X, son père` -> X's child relation on the other side
    dependent = {"father": "child", "mother": "child", "uncle": "nephew or niece", "aunt": "nephew or niece"}
    out = [(j, dependent[r], i) if r in dependent else (i, r, j) for i, r, j in out]
    return list(dict.fromkeys(out))


def firm_positions(text, parties, records, entities, members) -> list[tuple[int, str, int]]:
    """ (person mention, position, firm mention): the listed partners' positions in their firm (`A. M. Armand Cabany,
        …, associé et gérant`) and `<position> de la Société X` after a person in the same sentence (`M. Armand
        Cabany, à raison de sa position spéciale de directeur-gérant de la Société A. Cabany et Cie`). """
    out = []
    for i, firm in members.items():
        out += [(i, v["text"], firm) for v in records[i]["role"]]
    firms = [k for k, r in enumerate(records) if r["type"] == "organisation"]
    for e in entities:
        if e["label"] != "corporate_position":
            continue
        link_ = re.match(r"\s+(?:de\s+la|de\s+ladite|du|de)\s+", text[e["end"]:e["end"] + 20])
        if not link_:
            continue
        firm = next((k for k in firms if parties[k]["start"] == e["end"] + link_.end()
                     or 0 <= parties[k]["start"] - (e["end"] + link_.end()) <= 9), None)
        person = next((k for k in reversed(range(len(parties))) if records[k]["type"] == "person"
                       and parties[k]["end"] <= e["start"] and e["start"] - parties[k]["end"] <= 150
                       and not re.search(r"[.;]\s", text[parties[k]["end"]:e["start"]])), None)
        if firm is not None and person is not None and (person, e["text"], firm) not in out:
            out.append((person, e["text"], firm))
    return out


def add_role(record: dict, role: str) -> None:
    if role not in record["roles"]:
        record["roles"] = [x for x in record["roles"] if x != "mentioned"] + [role]


def roles_of(text, parties, records, i, represented, members, partners, deed, witnesses) -> list[str]:
    """ The roles of a mention (see the module docstring); `party` only for a listed comparant of the deed section,
        `founder` / `liquidator` / appointments are added by link(). """
    r, roles = records[i], []
    words = " ".join(v["text"] for v in r["occupation"] + r["role"]).lower()
    start = parties[i]["start"]
    before = text[max(0, start - 70):start]
    if re.search(r"(?i)(?:par-?\s?devant|devant|ministère\s+de)\s+(?:M\s*e|Me|Mc|Maître)\.?\s*$|\bvoor\s+(?:Mr|meester)\.?\s*$",
                 before):
        roles.append("notary")
    elif re.search(r"notair|notaris|notary", words) and (
            re.search(r"(?i)par-?devant|devant|ministère\s+de|reçu\s+par|notaire\s+$|\bvoor\s+(?:Mr|meester|ons)\.?\s*$|"
                      r"notaris\s+$", before)
            or re.match(r"[^.;]{0,40}soussigné", text[parties[i]["end"]:parties[i]["end"] + 60])
            or re.search(r"(?i)pour\s+expédition\s*:?\s*$", before)):
        roles.append("notary")  # the notary of this deed or of an act it cites, not a party who is a notary
    if re.search(r"témoin|getuig|witness", words) or i in witnesses:
        roles.append("witness")
    if re.search(r"(?i)\b(?:receveur|greffier|conservateur|ontvanger|griffier)\b(?!\s+communal)", words) and \
            re.search(r"(?i)enregistr|reçu|geregistreerd|droits?|ontvangen", text[max(0, start - 250):start]):
        roles.append("official")  # who signs the registration stamp, not a municipal receveur
    elif re.search(r"(?i)légalisation", text[max(0, start - 300):start]) and \
            re.search(r"(?i)\(sign[ée]\)\s*$", text[max(0, start - 15):start]):
        roles.append("official")  # `… pour légalisation de la signature de Me X … (Signé) Baertsoen`
    elif re.search(r"(?i)droits?\s+de\s+[^;\n]{0,40}\bpar\s+(?:M\.?\s*)?$", before):
        roles.append("official")  # `enregistré …, aux droits de 6 fr. 60 c., par M. Gombert`
    begin = deed["start"]  # after the act header (`145. — Extrait d'un acte de société entre MM. Lambotte frères`)
    if re.match(r"\s*\d{1,4}(?:\s?(?:bis|ter))?\s*\.\s*[—–-]", text[begin:begin + 20]):
        line_end = text.find("\n", begin)
        begin = line_end if 0 <= line_end < deed["end"] else begin
    comparants = COMPARANTS.search(text, begin, deed["end"])
    if comparants is None:
        listing = FIRST_LIST.search(text, begin, min(deed["end"], begin + 1500))
        pre = text[begin:listing.start()] if listing else ""
        if listing and re.search(r"(?i)\b(?:acte|aktie|akte|contrat|kontrakt|extrait|extrakt)\b", pre) and \
                not re.search(r"(?i)nomm|élu|administrat|commissair|assemblée|actionnaires|souscri|bilan|savoir", pre):
            comparants = listing
    # a representative is no party, unless listed as a comparant himself (`2° M. Courty, …, agissant A. en nom
    # personnel ; B. … comme mandataire de M. Robert`)
    if comparants and "notary" not in roles and (i not in represented.values() or listed(text, start)):
        inline = re.match(r"(?i)entre\s+(?!les\s+soussign|:)", comparants.group(0)) is not None
        closing = (ENTRE_CLOSING if inline else CLOSING).search(text, comparants.end())
        in_block = comparants.end() <= start < min(closing.start() if closing else len(text), deed["end"])
        first = all(parties[k]["start"] < comparants.end() for k in range(i))
        # `A, meubelgarnierder …, te Antwerpen ; B, en C,`: the next item of the list after `;` / `en` / `et`
        prior = next((k for k in range(i - 1, -1, -1) if records[k]["type"] == records[i]["type"]), None)
        follows = _FOLLOWS and prior is not None and "party" in records[prior].get("roles", []) and \
            parties[prior]["start"] >= comparants.end() and not inline and \
            re.search(r"(?:;|,?\s+(?:et|en))\s*$", text[parties[prior]["end"]:start]) and \
            not re.search(r"\n\n(?!\s*$)", text[parties[prior]["end"]:start].rstrip()) and \
            not sentence_end(text[parties[prior]["end"]:start])
        # `intervenu entre MM. A, B, négociants, …, C, fabricant, …, et Mme D, …`: every name of the inline list, not a
        # relative named inside it (`épouse de M. X`)
        in_list = _INLINE_LIST and inline and prior is not None and "party" in records[prior].get("roles", []) and \
            parties[prior]["start"] >= comparants.end() and r["type"] == "person" and \
            not sentence_end(text[parties[prior]["end"]:start]) and len(text[parties[prior]["end"]:start]) <= 250 and \
            not re.search(r"(?i)\b(?:de|d['’]|épouse|epouse|veuve|fils|fille|van|echtgenoote?)\s+(?:(?:feu|M|MM|Mme|Mr)\.?\s*)?$",
                          text[max(0, start - 30):start])
        if in_block and (listed(text, start) or first or i in members or follows or in_list):
            roles.append("party")  # a listed comparant (`2° M. X`, `A. M. Y`), not a child or a late husband
    if i in partners:
        roles.append("partner")
    if r["shares"]:
        roles.append("subscriber")
    if i in represented.values():
        roles.append("representative")
    return roles or ["mentioned"]


def constituting(text: str, parties: list[dict], records: list[dict], deed: dict) -> set[int]:
    """ The persons of the list right before `ont déclaré avoir constitué` / `forment une société` in the deed section
        (`…, M. Henri Boland, …, et M. Edouard Kupper, …, ont déclaré …`): the last one before the verb in the same
        clause, and those joined to it by `et`. """
    out = set()
    for m in CONSTITUTE.finditer(text, deed["start"], deed["end"]):
        before = [k for k in range(len(parties)) if parties[k]["end"] <= m.start()]
        if not before:
            continue
        k = before[-1]
        gap = text[parties[k]["end"]:m.start()]
        if len(gap) > 300 or sentence_end(gap) or ";" in gap or "\n\n" in gap.rstrip():  # the verb may open a
            continue  # paragraph: `M. A, …, et ⏎ M. B, fabricant à Courtrai, ⏎⏎ Ont constitué entre eux une société`
        while k >= 0 and not ({"witness", "notary", "official"} & set(records[k]["roles"])):
            out.add(k)
            if k == 0:
                break
            gap = text[parties[k - 1]["end"]:parties[k]["start"]]
            if not JOINED.search(gap) or sentence_end(gap) or ";" in gap or len(gap) > 250:
                break
            k -= 1
    return out


def agreeing(text: str, parties: list[dict], records: list[dict], deed: dict) -> set[int]:
    """ The persons who open the sentence of `sont convenus de ce qui suit` (`Le sieur Maurice Courtain, gérant, et
        tous les autres associés, …, sont convenus …`): the first one, at most a title or `Le sieur` before it, and
        those joined to it by `et`. """
    from src.processors.text_processor.structure.acts import sentences
    out = set()
    for a, b in sentences(text, deed["start"], deed["end"]):
        if not AGREED.search(text[a:b]):
            continue
        first = next((k for k in range(len(parties)) if a <= parties[k]["start"] < b), None)
        if first is None or records[first]["type"] != "person" or \
                not re.fullmatch(r"(?i)[\s\d°.)-]*(?:(?:les?|la)\s+)?(?:sieurs?|dames?|demoiselles?|MM?|Mmes?|Mlles?|"
                                 r"messieurs|monsieur|madame)?\.?\s*", text[a:parties[first]["start"]]):
            continue
        k = first
        while k < len(parties) and a <= parties[k]["start"] < b and records[k]["type"] == "person" and \
                not ({"witness", "notary", "official"} & set(records[k]["roles"])):
            out.add(k)
            gap = text[parties[k]["end"]:parties[k + 1]["start"]] if k + 1 < len(parties) else ""
            if not JOINED.search(gap) or ";" in gap or len(gap) > 250:
                break
            k += 1
    return out


def witness_lists(text: str, parties: list[dict], records: list[dict]) -> set[int]:
    """ `en présence de X, occ, et de Y, occ, tous deux demeurant à Z, témoins`: every person named between the
        phrase and `témoins` (same passage, <= 400 chars). """
    out = set()
    for m in IN_PRESENCE.finditer(text):
        if re.match(r"(?i)(?:dudit|de\s+ladite|desdits|desdites|du\s+susdit)\b", text[m.end():m.end() + 15]):
            continue  # `en présence dudit M. Henri Dujardin, qui ratifie`: someone named before, no witness
        t = re.search(r"(?i)\btémoins?\b|\bgetuigen\b", text[m.end():m.end() + 400])
        if not t or sentence_end(text[m.end():m.end() + t.start()]):
            continue
        end = m.end() + t.start()
        out |= {i for i, p in enumerate(parties) if m.end() <= p["start"] and p["end"] <= end
                and records[i]["type"] == "person"}
    for m in WITNESSES_AFTER.finditer(text):  # `Présent comme témoins M. X, curé-doyen, et M. Y, vicaire`
        # the sentence end, not after an honorific or an initial (`M. X`, `J.-B. Derie`)
        stop = re.search(r"(?<!\bM)(?<!\bMM)(?<!\bMme)(?<!\bMlle)(?<!\bMr)(?<!\b[A-Z])\.(?=\s+[A-ZÀ-Ý])|\n\n|;",
                         text[m.end():m.end() + 400])
        end = m.end() + (stop.start() if stop else 400)
        out |= {i for i, p in enumerate(parties) if m.end() <= p["start"] < end and records[i]["type"] == "person"}
    return out


def appointments(text: str, entities: list[dict], parties: list[dict]) -> dict[int, str]:
    """ `sont nommés administrateurs pour la première fois : M. A …; M. B …` -> {mention: role}; the list runs over
        the following lines that open with a title or a list mark. `à ces fonctions` takes the position named in the
        preceding sentences (`… surveillées par trois commissaires … Sont nommés … à ces fonctions :`). """
    out = {}
    heads = []  # (role, offset where its list starts)
    for m in APPOINTED.finditer(text):
        head = m.group(1)
        positions = [e for e in entities if e["label"] == "corporate_position" and m.start() <= e["start"] < m.end()]
        if not positions and re.search(r"(?i)ces\s+fonctions|cette\s+fonction", head):
            positions = [e for e in entities if e["label"] == "corporate_position"
                         and m.start() - 400 <= e["start"] < m.start()][-1:]
        role = next((name for e in positions for pattern, name in APPOINTED_ROLE if pattern.search(e["text"])), None)
        if role is None and not positions:  # the position words were not tagged: `a nommé comme administrateurs :`
            role = next((name for pattern, name in APPOINTED_ROLE if pattern.search(head)), None)
        if role is not None:
            heads.append((role, m.end()))
    k = 0
    while k < len(heads):
        role, start = heads[k]
        k += 1
        end, pos = start, start
        first_line = text[pos:].split("\n", 1)[0]
        if first_line.strip():  # the list starts on the same line
            end = pos + len(first_line)
        pos = end
        for line in re.finditer(r"[^\n]*\n?", text[pos:]):
            if not line.group(0):
                break
            if not line.group(0).strip():
                end = pos + line.end()
                continue
            if not LIST_LINE.match(line.group(0)):
                break
            end = pos + line.end()
        for i, p in enumerate(parties):
            if start <= p["start"] < end:
                out[i] = role
        # `… Crepaux, Joseph.  Bilan au 31 mars 1909.  Et commissaires: M. Dacosse, …`: a second list follows
        more = re.search(r"(?i)\bet\s+(?:comme\s+)?((?:commissaire|administrateur|liquidateur|directeur|gérant)s?)\s*:",
                         text[end:end + 150])
        if more:
            name = next(n for pattern, n in APPOINTED_ROLE if pattern.search(more.group(1)))
            heads.insert(k, (name, end + more.end()))
    return out


def contributors(text: str, parties: list[dict], records: list[dict], deed: list[dict]) -> set[int]:
    """ `Les comparants sub n° 1 font apport de …`: the party listed under 1° (A. Cabany et Cie); otherwise the
        parties named in the sentence before `font apport`, or every party for `Les comparants font apport`. """
    out = set()
    for m in re.finditer(r"(?i)font\s+apport|fait\s+apport|apportent\s+à\s+la\s+société", text):
        if not any(sec["start"] <= m.start() < sec["end"] for sec in deed):
            continue
        start = max([k.end() for k in re.finditer(r"[.!?:]\s+(?=[A-ZÀ-Ý])|\n\n", text[:m.start()])] + [0])
        sub = re.search(r"(?i)sub\s+n[°o º]*\s*(\d+)", text[start:m.start()])
        if sub:
            item = re.search(rf"(?:^|\n)\s*{sub.group(1)}\s*(?:°|º|\^\s*\{{?\s*(?:o|\\circ)\s*\}}?)", text)
            if item:
                out |= {i for i, p in enumerate(parties[:]) if 0 <= p["start"] - item.end() <= 60
                        and "party" in records[i]["roles"]}
                continue
        named = {i for i, p in enumerate(parties) if start <= p["start"] < m.start() and "party" in records[i]["roles"]}
        if not named and re.search(r"(?i)\bles\s+(?:comparants|fondateurs|associés)\s*$", text[start:m.start()]):
            named = {i for i, r in enumerate(records) if "party" in r["roles"]}  # `Les comparants font apport :`
        out |= named
    return out


def inline_appointments(text: str, parties: list[dict], records: list[dict]) -> dict[int, str]:
    """ Appointments written in a sentence, not as a `:` list: the persons named before `sont nommés <role>` (or after
        it, up to `en remplacement de`) get the role; those after `en remplacement de` are the outgoing ones
        (`former administrator`). """
    from src.processors.text_processor.structure.acts import CONDITIONAL, sentences

    names = {"administrat": "administrator", "commissaire": "auditor", "directeur": "director", "gérant": "manager",
             "liquidat": "liquidator"}
    out = {}
    for m in QUALITY_ITEM.finditer(text):  # `En qualité d'administrateur : M. X ;` after `Sont réélus :`
        if not APPOINTING.search(text[max(0, m.start() - 300):m.start()]):
            continue
        role = next(v for k, v in names.items() if m.group(1).lower().startswith(k))
        stop = re.search(r";|\n|(?<![A-ZÀ-Ý])(?<!\bMM)(?<!\bMme)\.\s+(?=[A-ZÀ-Ý])|\d{1,2}\s*°", text[m.end():m.end() + 300])
        end = m.end() + (stop.start() if stop else 300)
        for k, p in enumerate(parties):
            if m.end() <= p["start"] < end and records[k]["type"] == "person":
                out.setdefault(k, role)
    for x, y in sentences(text, 0, len(text)):
        m = INLINE_APPOINTED.search(text, x, y)
        active = None if m else ACTIVE_APPOINTED.search(text, x, y)
        if active and not CONDITIONAL.search(text[x:active.start()]):  # the persons after it only
            role = next(v for k, v in names.items() if active.group(1).lower().startswith(k))
            replaced = re.search(r"(?i)\ben\s+remplacement\s+de\b", text[active.end():y])
            cut = active.end() + replaced.start() if replaced else y
            for k, p in enumerate(parties):
                if records[k]["type"] == "person" and active.end() <= p["start"] < cut:
                    out.setdefault(k, role)
                elif records[k]["type"] == "person" and replaced and cut <= p["start"] < y:
                    out.setdefault(k, f"former {role}")
            continue
        if not m or CONDITIONAL.search(text[x:y]):
            continue
        role = next(v for k, v in names.items() if m.group(1).lower().startswith(k))
        replaced = re.search(r"(?i)\ben\s+remplacement\s+de\b", text[m.end():y])
        cut = m.end() + replaced.start() if replaced else y
        for k, p in enumerate(parties):
            if records[k]["type"] != "person":
                continue
            if x <= p["start"] < m.start() or m.end() <= p["start"] < cut:
                out.setdefault(k, role)
            elif replaced and cut <= p["start"] < y:
                out.setdefault(k, f"former {role}")
    return out


def liquidators(text: str, parties: list[dict], records: list[dict], deed: list[dict]) -> set[int]:
    """ `MM. Sleyp et Coenraets sont chargés de la liquidation`: the persons named in that sentence (by their mention,
        or by a surname that only one party of the deed has). """
    from src.processors.text_processor.structure.merge import parse_name

    out = set()
    surnames: dict[str, set[int]] = {}
    for i, r in enumerate(records):
        if r["type"] == "person":
            surnames.setdefault(parse_name(r["name"]["text"])["surname"], set()).add(i)
    for m in LIQUIDATION.finditer(text):
        if not any(sec["start"] <= m.start() < sec["end"] for sec in deed):
            continue
        start = max([k.end() for k in re.finditer(r"[.!?:]\s+(?=[A-ZÀ-Ý])|\n\n", text[:m.start()])] + [0])
        named = {i for i, p in enumerate(parties) if start <= p["start"] < m.start()}
        if not named:
            for w in re.findall(r"[A-ZÀ-Ý][\wà-ÿ'’-]{2,}", text[start:m.start()]):
                ids = {i for i in surnames.get(parse_name(w)["surname"], set()) if "party" in records[i]["roles"]}
                named |= ids
        out |= named
    return out


def share_list_roles(text: str, parties: list[dict], records: list[dict]) -> None:
    """ A plural role or occupation after a list of names (`A, B, C et D, administrateurs.`) belongs to every name of
        the list, not only to the last one. """
    i = 0
    while i < len(parties):
        j = i
        numbered = False
        while j + 1 < len(parties):
            gap = text[parties[j]["end"]:parties[j + 1]["start"]]
            if re.fullmatch(r"\s*(?:,|et|&|;)\s*(?:et\s+)?(?:[A-ZÀ-Ý]{1,4}\.?\s*)?", gap):  # `M. A ; M. B, et M. C, Fabricants`
                j += 1
            elif re.fullmatch(r"\s*(?:,|et|&|;)?\s*(?:et\s+)?(?:\d{1,2}\s*(?:°|º|\^\s*\{[^}]*\})\s*\$?\s*)"
                              r"(?:[A-ZÀ-Ý]{1,4}\.?\s*)?", gap):
                j, numbered = j + 1, True  # `1° M. A ; 2° M. B, Propriétaires, domiciliés à X`
            else:
                break
        if j > i:
            last = records[j]
            plural_home = last["city"] is not None and re.search(
                r"(?i)\b(?:domiciliés|demeurant\s+tous|tous\s+\w+\s+demeurant|l['’]un\s+et\s+l['’]autre)\b",
                text[parties[j]["end"]:last["city"]["start"]])
            for k in range(i, j):  # `A et B, négociants, domiciliés à X, rue Y`: the residence of the last is theirs
                if numbered and not plural_home:
                    break  # a numbered list shares a residence only when it is said in the plural
                for field in ("city", "city_qualifier", "street_address", "country"):
                    if records[k][field] is None and last[field] is not None:
                        records[k][field] = last[field]
            for field in ("role", "occupation"):
                plural = [v for v in last[field] if re.search(r"[sx]\b", v["text"].split()[0])]
                for k in range(i, j):
                    for v in plural:
                        if v not in records[k][field]:
                            records[k][field].append(v)
        i = j + 1


def in_header(e: dict, header: tuple[int, int] | None) -> bool:
    return header is not None and header[0] <= e["start"] and e["end"] <= header[1]


def company_record(text: str, entities: list[dict], header: tuple[int, int] | None, used: set[int]) -> dict:
    """ The deed's company: from the act header first, then deed-wide (seat, capital, date, registration). """
    def first(label, where=lambda e: True):
        for e in entities:
            if e["label"] == label and where(e):
                used.add(id(e))
                return value(e)
        return None

    head = (lambda e: in_header(e, header)) if header else (lambda e: True)
    company = lambda e: not COURT.search(e["text"])  # a court is never the deed's company
    founded = lambda e: bool(FOUNDED.search(text[max(0, e["start"] - 60):e["start"]]))  # the deed's own company
    record = {
        "name": first("organization_name", lambda e: founded(e) and company(e))
        or first("organization_name", lambda e: head(e) and company(e)) or first("organization_name", company),
        "legal_form": first("legal_structure", lambda e: head(e) and bool(LEGAL_FORM.search(e["text"])))
        or first("legal_structure", lambda e: bool(LEGAL_FORM.search(e["text"]))),
        "seat": None, "seat_qualifier": None, "capital": [], "capital_category": [],
    }  # the deed's own date, act, registration and cited acts: acts.deed_record (dates / acts named are unlinked)
    founded_at = record["name"]["start"] if record["name"] else 0
    offices = [i for i, e in enumerate(entities) if e["label"] == "office_type"]
    offices = [i for i in offices if entities[i]["start"] >= founded_at] + [i for i in offices if entities[i]["start"] < founded_at]
    for i in offices:  # seat: an office_type (after the founded company first) and the first city after it
        e = entities[i]
        city = next((c for c in entities[i + 1:] if c["label"] == "city" and c["start"] - e["end"] < 60), None)
        if city:
            record["seat"], record["seat_qualifier"] = value(city), city_qualifier(text, city["end"])
            used.update({id(e), id(city)})
            break
    for e in entities:
        if e["label"] in ("amount", "capital_nominal_value") and \
                money_kind(text, e["start"], e["end"]) == "capital_nominal_value":
            record["capital"].append(value(e))
            used.add(id(e))
        elif e["label"] == "capital_category":
            record["capital_category"].append(value(e))
            used.add(id(e))
    # the shares the capital is divided into: `capital de 1,250,000 francs, représentés par 2,500 actions de 500 francs`
    record["share_count"] = record["share_value"] = record["duration"] = None
    if record["capital"]:
        after = record["capital"][0]["end"]
        q = next((e for e in entities if e["label"] in ("quantity", "number_of_shares")
                  and 0 <= e["start"] - after < 80), None)
        if q:
            record["share_count"] = value(q)
            used.add(id(q))
            v = next((e for e in entities if e["label"] in ("amount", "share_nominal_value")
                      and 0 <= e["start"] - q["end"] < 20), None)
            if v:
                record["share_value"] = value(v)
                used.add(id(v))
    duration = next((e for e in entities if e["label"] == "time_period"
                     and re.search(r"(?i)durée|duur|duration", text[max(0, e["start"] - 60):e["start"]])), None)
    if duration:
        record["duration"] = value(duration)
        used.add(id(duration))
    return record
