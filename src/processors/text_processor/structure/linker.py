""" Rule-based linking of NER entities into a company record and party records (v1).

    Parties are the persons (and firms such as `Van Cutsem fils et Cie`). A party's segment runs from its name to the
    next party or a hard boundary: `;`, a blank line (paragraph break), a list number (`2°`, `7.`), or a sentence end
    that is not an abbreviation (`M.`, `MM.`, `Me`, an initial). Inside the segment, its attributes: occupations,
    roles, residence (city after `demeurant / domicilié à`, with the bracket qualifier, street, country), quantities
    (shares or votes, by the noun), securities, share value. Right before the name (<= PRE chars, same clause): its
    title (-> gender) and a role or occupation (`le notaire X`). The company record comes from the act header
    (`4673. — Name, legal form, à City. — Act.`) and from deed-wide patterns (seat, capital, date, registration).
    Everything not used is returned as unlinked.

    Input entities: dicts with label, text, start, end (offsets in the deed text) and optionally confidence.
"""

import re

from src.processors.text_processor.structure.merge import merge_parties, surname_text
from src.utils.gliner_utils.conventions import (ARCHIVE_REF, COURT, city_qualifier, is_firm, money_kind,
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
DEED_NUMBER = re.compile(r"(?i)(?:numéro|n°|no\.?|nr\.?)\s*\d|\d{3,}")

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


def link(text: str, entities: list[dict], header: tuple[int, int] | None = None) -> dict:
    entities = sorted(entities, key=lambda e: (e["start"], -e["end"]))
    entities = [e for e in entities if not place_as_person(text, e, entities)]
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
            elif label == "occupation":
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
    for i, r in enumerate(records):
        r["roles"] = roles_of(text, parties, records, i, represented, members, partner)
    for i in range(1, len(records)):  # `Jean Sleyp et Victor Coenraets`: joined to a founder, a founder too
        if "founder" in records[i - 1]["roles"] and "founder" not in records[i]["roles"] and \
                re.fullmatch(r"\s*(?:,|et|&)\s*", text[parties[i - 1]["end"]:parties[i]["start"]]):
            records[i]["roles"] = [x for x in records[i]["roles"] if x != "mentioned"] + ["founder"]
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
    for k, person in enumerate(persons):
        person["id"] = k
        for field in ("represented_by", "represents", "member_of", "widow_of"):
            person.setdefault(field, [])
    company = company_record(text, entities, header, used)
    unlinked = [value(e) | {"label": e["label"]} for e in entities if id(e) not in used]
    return {"company": company, "persons": persons, "mentions": records, "unlinked": unlinked}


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


def roles_of(text, parties, records, i, represented, members, partners) -> list[str]:
    """ The roles of a mention in the deed: notary, witness, official, founder, partner, subscriber, representative;
        `mentioned` when none applies (a child, a late husband, a person referred to). """
    r, roles = records[i], []
    words = " ".join(v["text"] for v in r["occupation"] + r["role"]).lower()
    start = parties[i]["start"]
    before = text[max(0, start - 70):start]
    if re.search(r"notair|notaris|notary", words) and (
            re.search(r"(?i)par-?devant|devant|ministère\s+de|reçu\s+par|notaire\s+$", before)
            or re.match(r"[^.;]{0,40}soussigné", text[parties[i]["end"]:parties[i]["end"] + 60])):
        roles.append("notary")  # the notary of this deed or of an act it cites, not a party who is a notary
    if re.search(r"témoin|getuig|witness", words):
        roles.append("witness")
    if re.search(r"(?i)\b(?:receveur|greffier|conservateur|ontvanger|griffier)\b(?!\s+communal)", words) and \
            re.search(r"(?i)enregistr|reçu|geregistreerd|droits?|ontvangen", text[max(0, start - 250):start]):
        roles.append("official")  # who signs the registration stamp, not a municipal receveur
    comparants = COMPARANTS.search(text)
    if comparants and "notary" not in roles and i not in represented.values():
        closing = CLOSING.search(text, comparants.end())
        in_block = comparants.end() <= start < (closing.start() if closing else len(text))
        first = all(parties[k]["start"] < comparants.end() for k in range(i))
        if in_block and (listed(text, start) or first or i in members):
            roles.append("founder")  # a listed party (`2° M. X`, `A. M. Y`), not a child or a late husband named in it
    if i in partners:
        roles.append("partner")
    if r["shares"]:
        roles.append("subscriber")
    if i in represented.values():
        roles.append("representative")
    return roles or ["mentioned"]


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

    def every(label, where=lambda e: True):
        out = []
        for e in entities:
            if e["label"] == label and where(e):
                used.add(id(e))
                out.append(value(e))
        return out

    head = (lambda e: in_header(e, header)) if header else (lambda e: True)
    company = lambda e: not COURT.search(e["text"])  # a court is never the deed's company
    founded = lambda e: bool(FOUNDED.search(text[max(0, e["start"] - 60):e["start"]]))  # the deed's own company
    record = {
        "name": first("organization_name", lambda e: founded(e) and company(e))
        or first("organization_name", lambda e: head(e) and company(e)) or first("organization_name", company),
        "legal_form": first("legal_structure", lambda e: head(e) and bool(LEGAL_FORM.search(e["text"])))
        or first("legal_structure", lambda e: bool(LEGAL_FORM.search(e["text"]))),
        "header_city": first("city", head) if header else None,
        "act": first("legal_act", head) if header else None,
        "seat": None, "seat_qualifier": None, "capital": [], "capital_category": [],
        "date": first("date"),
        "legal_acts": every("legal_act"),
        "deed_numbers": every("deed_number", lambda e: bool(DEED_NUMBER.search(e["text"]))),
        "registrations": every("archive_reference", lambda e: bool(ARCHIVE_REF.search(e["text"]))),
        "corporate_bodies": every("corporate_body"),
    }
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
