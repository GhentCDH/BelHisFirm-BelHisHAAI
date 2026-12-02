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

    Input entities: dicts with label, text, start, end (offsets in the deed text) and optionally confidence.
"""

import re

from src.processors.text_processor.structure.merge import merge_parties, surname_text
from src.utils.gliner_utils.conventions import (COURT, city_qualifier, is_firm, money_kind,
                                                quantity_kind)

REPRESENTED = re.compile(r"(?i)représenté(?:e|s|es)?\s+(?:ici\s+|aux\s+présentes\s+)?par|par\s+l['’]intermédiaire\s+de|"
                         r"vertegenwoordigd\s+door|represented\s+by")
COMPARANTS = re.compile(r"(?i)ont\s+comparu|a\s+comparu|entre\s+les\s+soussignés|sont\s+comparus|"
                        r"zijn\s+verschenen|have\s+appeared")
CLOSING = re.compile(r"(?i)\blesquel(?:s|les)\b|il\s+a\s+été\s+convenu|ont\s+arrêté|déclarent\s+(?:constituer|"
                     r"former)|art\.?\s*1(?:er)?\b")
TOP_LEVEL = re.compile(r"(?:^|\n)\s*\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?)")
# `directeur du collège royal à Ath`: a few lowercase words of the occupation before the city
LONG_OCCUPATION = re.compile(r"^\s*(?:du|de\s+la|de\s+l['’]|des|de|au|aux)\s+[a-zà-ÿ'’ -]{2,40}?\s+(?:à|au|en)\s*$")

# a company field is only filled with a value that looks like one (zero-shot NER mixes types here)
LEGAL_FORM = re.compile(r"(?i)soci[ée]t[ée]|commandite|anonyme|coopérative|nom\s+collectif|vennootschap|"
                        r"maatschappij|compagnie|company|\bS\.\s?A\.")
FOUNDED = re.compile(r"(?i)(?:sous\s+la\s+dénomination\s+(?:de\s+)?|sous\s+la\s+raison\s+sociale\s+(?:de\s+)?|"
                     r"dénommée\s+|onder\s+de\s+benaming\s+|under\s+the\s+name\s+(?:of\s+)?)[«\"“\s]*$")

PRE = 30
ABBREVIATION = re.compile(r"(?:\b(?:M|MM|Mme|Mlle|Me|Dr|Mr|St|Ste|Cie|C°|n°|no|Art|art|fr|c|vol|fol|Vve|av|bd|ch)|"
                          r"\b[A-ZÀ-Ý]|\b[A-ZÀ-Ý][a-zà-ÿ]{0,2}|\d)$")
LIST_NUMBER = re.compile(r"(?:^|\n|\s)(\d{1,3})\s*[°º)]\s|(?:^|\n)\s*(\d{1,3})\.\s+(?=[A-ZÀ-Ý])")
RESIDENCE_CUE = re.compile(r"(?:demeur\w*|domi\w*|résid\w*|habit\w*|wonende|woonachtig)\s+"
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
FOUNDING = re.compile(r"(?i)il\s+est\s+formé|est\s+formée\s+|forment\s+(?:entre\s+eux\s+)?une\s+société|"
                      r"(?:déclarent|ont\s+déclaré)\s+(?:constituer|former)|constituent\s+(?:entre\s+eux\s+)?une\s+société|"
                      r"ont\s+arrêté\s+(?:ainsi\s+qu['’]il\s+suit\s+)?les\s+statuts|opgericht")
LIQUIDATION = re.compile(r"(?i)chargée?s?\s+de\s+(?:la\s+)?liquidation|nommée?s?\s+liquidat(?:eur|rice)s?")
# `sont nommés administrateurs pour la première fois :` / `Sont nommés pour la première fois à ces fonctions :`
APPOINTED = re.compile(r"(?i)\b(?:sont|est|ont\s+été|a\s+été)\s+nommée?s?\b([^.:;]{0,80}?):")
APPOINTED_ROLE = [(re.compile(r"(?i)administrat"), "administrator"), (re.compile(r"(?i)commissaire"), "auditor"),
                  (re.compile(r"(?i)liquidat"), "liquidator"), (re.compile(r"(?i)directeur|gérant|directrice"), "director")]
LIST_LINE = re.compile(r"^\s*(?:MM?\.|Mme|Mlle|Me|M\^\{me\}|[A-Z]\.\s|\d{1,2}\s*[°º)]|[-–•])")
# `en présence d'Étienne Savoye, marchand, et Léopold Brunel, zingueur, tous deux demeurant à Ath, témoins requis`
IN_PRESENCE = re.compile(r"(?i)en\s+(?:la\s+)?présence\s+(?:de|d['’]|des|du)\s*")
# a corporate position at another institution is an occupation: `directeur du collège royal à Ath`
OUTSIDE_POSITION = re.compile(r"(?i)^\s*(?:du|de\s+la|de\s+l['’]|des)\s+(?!soci|compagn|firme|maison|conseil|"
                              r"assemblée|commission|établissement)[a-zà-ÿ]")
GENERIC_ROLE = re.compile(r"(?i)\b(?:des|aux|les|tous\s+les)\s+$")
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
                       r"avec|chacune|chacun)\b)*$", re.IGNORECASE)


def boundaries(text: str) -> list[int]:
    """ Offsets where a party's clause ends. """
    out = {m.start() for m in re.finditer(r";|\n\n", text)}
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
        notary = re.search(r"(?:M\s*\^?\s*\{?\s*[ec]\s*\}?|[Mm]aître)\.?\s+([A-ZÀ-Ý][^,]{1,60}?),?\s+notaire", head)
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


RECEVEUR_SIGNED = re.compile(r"(?i)le\s+receveur,?\s*\(?\s*sign[ée]\s*\)?\s*,?\s*"
                             r"(?-i:([A-ZÀ-Ý][A-ZÀ-Ý'’\-]+(?:\s+[A-ZÀ-Ý][A-ZÀ-Ý'’\-]+){0,3}))")


def rule_entities(text: str, entities: list[dict]) -> list[dict]:
    """ Names the NER misses in a fixed formula: `Le receveur, (signé) DE LANGE` (person + occupation). """
    added = []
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


def link(text: str, entities: list[dict], header: tuple[int, int] | None = None) -> dict:
    entities = sorted(entities, key=lambda e: (e["start"], -e["end"]))
    entities = [e for e in entities if not place_as_person(text, e, entities)]
    entities = sorted(entities + rule_entities(text, entities), key=lambda e: (e["start"], -e["end"]))
    secs = sections(text)
    stops = boundaries(text)
    parties = [e for e in entities if e["label"] in PARTY_TYPES
               or (e["label"] == "organization_name" and is_firm(e["text"]) and not in_header(e, header))]
    used: set[int] = set()
    records = []
    for i, p in enumerate(parties):
        nxt = parties[i + 1]["start"] if i + 1 < len(parties) else len(text)
        end = min([s for s in stops if s >= p["end"]] + [nxt])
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
            before_name = start_floor <= e["start"] and e["end"] <= p["start"] and p["start"] - e["end"] <= PRE
            in_segment = p["end"] <= e["start"] and e["end"] <= end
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
                record["occupation"].append(value(e))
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
                    money_kind(text, e["start"], e["end"]) == "share_nominal_value":
                record["share_value"].append(value(e))
            else:
                continue
            used.add(id(e))
        # a residence cue picks the city right after it, if the first city of the segment was something else
        for e in entities:
            if e["label"] == "city" and p["end"] <= e["start"] < end and RESIDENCE_CUE.search(text[max(0, e["start"] - 25):e["start"]]):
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
        record["widow_prefix"] = bool(re.match(r"(?i)(?:veuve|vve|weduwe)\b", p["text"].strip())) or \
            bool(before and re.fullmatch(r"(?i)(?:veuve|vve\.?|weduwe)", before[-1]))
        record["section"] = section_of(secs, p["start"])
        records.append(record)
    widow_of = {}
    for i in range(len(parties) - 1):
        gap = text[parties[i]["end"]:parties[i + 1]["start"]]
        if records[i]["type"] == "person" and records[i + 1]["type"] == "person" and len(gap) <= 250 and \
                WIDOW_OF.search(gap) and not re.search(r";|\n\n", gap):
            records[i]["married_name"] = surname_text(parties[i + 1]["text"])
            records[i]["gender"] = "female"
            widow_of[i] = i + 1
    share_list_roles(text, parties, records)
    represented = representation(text, parties, records)
    members, partner = firm_members(text, parties, records, represented)
    deed = [sec for sec in secs if sec["label"] == "deed"]
    witnesses = witness_lists(text, parties, records)
    for i, r in enumerate(records):
        r["roles"] = roles_of(text, parties, records, i, represented, members, partner, deed[0], witnesses)
    for i in range(1, len(records)):  # `Jean Sleyp et Victor Coenraets`: joined to a party, a party too
        if "party" in records[i - 1]["roles"] and "party" not in records[i]["roles"] and \
                re.fullmatch(r"\s*(?:,|et|&)\s*", text[parties[i - 1]["end"]:parties[i]["start"]]):
            records[i]["roles"] = [x for x in records[i]["roles"] if x != "mentioned"] + ["party"]
    deed_text = "".join(text[sec["start"]:sec["end"]] for sec in deed)
    founding = bool(FOUNDING.search(deed_text))
    for r in records:
        if founding and "party" in r["roles"]:
            r["roles"].append("founder")
    for i, role in appointments(text, entities, parties).items():
        add_role(records[i], role)
    for i in liquidators(text, parties, records, deed):
        add_role(records[i], "liquidator")
    for i in contributors(text, parties, records, deed):
        add_role(records[i], "contributor")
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
    for i, j in widow_of.items():
        persons[index[i]].setdefault("widow_of", [])
        if index[j] not in persons[index[i]]["widow_of"]:
            persons[index[i]]["widow_of"].append(index[j])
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
            "sections": secs}


LIST_ITEM = re.compile(r"(?:^|\n|;)\s*(?:\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?|\.)|[A-Z]\.)[\s$]*"
                       r"(?:(?:M|MM|Mme|Mlle|Me|Dr|M\^\{me\})\.?\s*|La\s+|Le\s+)?$")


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
    return out


def firm_members(text, parties, records, represented) -> tuple[dict[int, int], set[int]]:
    """ The persons listed under a firm (`1° La Société … représentée par : A. M. X … ; B. M. Y …`) until the next
        top-level list number: mention -> firm mention; and those called partners (`Tous associés … de ladite
        firme`). Representatives of someone else are not members. """
    members, partners = {}, set()
    representatives = set(represented.values())
    for i, p in enumerate(parties):
        if records[i]["type"] != "organisation":
            continue
        intro = re.search(r"(?i)représentée?s?\s+par\s*:", text[p["end"]:p["end"] + 600])
        if not intro:
            continue
        nxt = p["end"] + intro.end()
        top = TOP_LEVEL.search(text, nxt)
        end = top.start() if top else len(text)
        block = [j for j in range(i + 1, len(parties)) if parties[j]["start"] < end and records[j]["type"] == "person"
                 and j not in representatives and listed(text, parties[j]["start"])]  # the listed partners only
        said_partners = bool(re.search(r"(?i)\bassociés?\b", text[nxt:end]))
        for j in block:
            members[j] = i
            if said_partners:
                partners.add(j)
    return members, partners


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
    if re.search(r"notair|notaris|notary", words) and (
            re.search(r"(?i)par-?devant|devant|ministère\s+de|reçu\s+par|notaire\s+$", before)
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
    comparants = COMPARANTS.search(text, deed["start"], deed["end"])
    if comparants and "notary" not in roles and i not in represented.values():
        closing = CLOSING.search(text, comparants.end())
        in_block = comparants.end() <= start < min(closing.start() if closing else len(text), deed["end"])
        first = all(parties[k]["start"] < comparants.end() for k in range(i))
        if in_block and (listed(text, start) or first or i in members):
            roles.append("party")  # a listed comparant (`2° M. X`, `A. M. Y`), not a child or a late husband
    if i in partners:
        roles.append("partner")
    if r["shares"]:
        roles.append("subscriber")
    if i in represented.values():
        roles.append("representative")
    return roles or ["mentioned"]


def witness_lists(text: str, parties: list[dict], records: list[dict]) -> set[int]:
    """ `en présence de X, occ, et de Y, occ, tous deux demeurant à Z, témoins`: every person named between the
        phrase and `témoins` (same passage, <= 400 chars). """
    out = set()
    for m in IN_PRESENCE.finditer(text):
        t = re.search(r"(?i)\btémoins?\b", text[m.end():m.end() + 400])
        if not t:
            continue
        end = m.end() + t.start()
        out |= {i for i, p in enumerate(parties) if m.end() <= p["start"] and p["end"] <= end
                and records[i]["type"] == "person"}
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
        parties named in the sentence before `font apport`. """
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
        out |= {i for i, p in enumerate(parties) if start <= p["start"] < m.start() and "party" in records[i]["roles"]}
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
        while j + 1 < len(parties) and re.fullmatch(r"\s*(?:,|et|&)\s*(?:et\s+)?(?:[A-ZÀ-Ý]{1,4}\.?\s*)?",
                                                    text[parties[j]["end"]:parties[j + 1]["start"]]):
            j += 1
        if j > i:
            last = records[j]
            for k in range(i, j):  # `A et B, négociants, domiciliés à X, rue Y`: the residence of the last is theirs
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
