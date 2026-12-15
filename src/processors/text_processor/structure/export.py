""" Deed records out: per deed a folder `<out>/<file_id>/` with `<file_id>.ner.json`, `<file_id>.entities.json` and
    `<file_id>.actors.csv`, and Label Studio tasks with the entities and the linker's links pre-filled as relations (the
    hand-checked evaluation set).

    JSON (empty fields left out), top-down:
      file        file_id (the OCR record), ocr_file, entities_file (the complete NER output), pages, scans
      deed        deed_number (Moniteur), year (Moniteur publication year, from the file name `YEAR_…`), deed_key
                  (`1880-343`), title, publication, event {type, secondary} (what the deed does), form (public | private), document (deed |
                  minutes | extract | award | balance sheet), date, place, notary, registration {office, date, reference} and deposit of the
                  deed itself, meetings (body, date, place, chair, secretary,
                  scrutineers, each with its own registration)
      company     the company the deed is about (what the deed does to it: deed.event), in this order: roles (its part
                  when it acts in its own deed), legal_form,
                  name, seat {street, house_number, city, arrondissement, province, country, at (the person at whose home
                  it is), transfers}, object (the whole clause), term {duration, start, end} (end only when written),
                  capital {amount, currency}, shares [{class, count, nominal_value, issued, allocation [{for, count,
                  paid_up, to}]}], financial_year_end {text, month, day}, general_meeting {text, month, day},
                  profit_distribution (the items as written; an item with sub-items {text, items}), voting_rights
                  (the clause as written), acts (the cited acts that describe it: constitution, modification, …)
      actors      persons and firms: id, type, name, legal_form (firms), variants, roles, honorific, occupation (the
                  full occupation: `ancien notaire`, `négociant en métal`), domicile (persons) / residence (notaries)
                  / seat (firms), street, house_number, arrondissement, province, country, distinctions, contribution
                  [{kind: cash, amount} | {kind: in kind, description}], positions_in [{position, organisation,
                  change: appointed | left | in office}], relatives [{relation, of}] (once, on the dependent person; also `heir`),
                  represented_by / represents / member_of / widow_of as {id, name}, acts (firms: the acts that
                  describe them); `occurrences`: each occurrence of the name with its section, roles and the
                  attributes found at that spot (the evidence)
      cited_acts  earlier acts the deed refers to that describe no actor (act, subject of a contract, date, notary, form, parties, registration)
      annexes     a record per procuration (notary, date, place, grantor, mandatary, witnesses, registration,
                  legalisation, other entities)
      statutes / inventory / review   the NER entities no field holds: in the articles (grouped by label), after
                  the closing formula, and the rest (likely NER errors or rule gaps)
      elements    page, scan, layout label and bbox of every element an evidence refers to
      processing  sections (deed / annex offsets) and warnings
    Evidence = {text, start, end, confidence, element}; dates = {text, iso}; references to actors = {id, name} (the
    deed's company: {id: company}).

    roles = the parts an actor plays in the deed: party (listed comparant of the deed, the principal a comparant acts
    for, or a minor through the guardian), founder (party of a deed that founds the company), contributor (apport),
    subscriber, representative (acts for a person, a firm or minors), grantor / mandatary (of an annexed procuration),
    notary (of the deed itself or an annexed act; a cited act's notary is mentioned), arbitrator (makes and signs
    an arbitral award), witness, official
    (legalisation), signatory (signs the deed, an extract or the accounts), seat host /
    former seat host (the seat is at their home), relative (named only as someone's relative), mentioned (none).
    Functions in a company are no roles: they are positions_in, with the change the deed records (administrator,
    auditor (commissaire), director, manager (gérant, directeur-gérant), managing director, chairman, liquidator,
    partner, limited partner (commanditaire), accountant, …): appointed (`sont nommés`, `est réélu`, `chargés de la
    liquidation`, joining partner), left (`en remplacement de`, retiring partner), in office (signing as such, a
    listed partner of a firm).

    CSV: one row per actor of the deed, the deed columns first and the same on every row (so the CSVs of many deeds
    stack). The company the deed is about is the first row (actor_id `company`; what the deed does to it is
    event), with the company-only columns (object, term, financial year end, general meeting, profit
    distribution, voting rights, acts). sections: where the actor appears, `deed` and/or `annex: procuration
    <notary>`. """

import csv
import json
import re
import uuid
from pathlib import Path

from src.utils.gliner_utils.conventions import firm_suffix, split_street

from src.processors.text_processor.structure import acts, linker
from src.processors.text_processor.structure import statutes as clauses_of

DEED_COLUMNS = ["file_id", "deed_number", "deed_date", "event", "company"]
ACTOR_COLUMNS = ["actor_id", "actor_type", "name", "alias", "name_variants", "legal_form", "roles", "honorific", "gender", "occupation",
                 "position", "positions_in", "distinctions", "relatives", "domicile", "residence", "seat", "city_qualifier",
                 "street", "house_number", "arrondissement", "province", "country", "contribution", "shares", "shares_total", "votes", "holdings", "represented_by", "represents",
                 "member_of", "married_name", "widow_of", "possible_persons", "sections",
                 "acts", "object", "term_duration", "term_start", "term_end", "seat_at", "financial_year_end",
                 "general_meeting", "profit_distribution", "voting_rights"]  # from `object` on: company row only
RELATION_OF = {"occupation": "has_occupation", "role": "serves_as", "title": "holds_honorific_title",
               "city": "resides_in", "street_address": "resides_at", "shares": "holds_shares", "votes": "holds_votes"}


# the deed's own notaries are named in its opening formula; a notary after an act word belongs to a cited act
OWN_NOTARY_CUE = re.compile(r"\b(?:par-?\s?devant|pardevant|devant|voor|before|requis|requièrent)\s+(?:nous|ons)?(?:[^.;]|(?<=\bM)\.|(?<=\bMM)\.|(?<=\bMr)\.|(?<=\bMe)\.|(?<=\bMes)\.){0,70}$",
                            re.I)
CITED_ACT_CUE = re.compile(r"\b(?:actes?|mandat|procuration|expédition|minutes?|aktie|akte|aktes|volmagt|volmacht|attorney|"
                           r"décision|délibération|prise)\b[^.;]{0,60}$", re.I)
# `le notaire Ectors, soussigné`, `le dit notaire Van Halteren a dressé le présent procès-verbal`: the deed's own notary
OWN_NOTARY_AFTER = re.compile(r"^\s*,?\s*(?:notaire\s*,?\s*)?soussign|^\s+a\s+dressé", re.I)


def flat(v) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        return v.get("text", "") if "text" in v else json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):  # each text once (`receveur communal` of four mentions)
        return " | ".join(dict.fromkeys(t for t in (flat(x) for x in v) if t))
    return str(v)


def evidence(deed, v):
    """ A value with the folder and paragraph file it comes from. """
    if isinstance(v, dict) and "start" in v:
        src = deed.source(v["start"])
        return {**v, **src} if src else v
    if isinstance(v, list):
        return [evidence(deed, x) for x in v]
    return v


def alias_of(name: str) -> str | None:
    from src.processors.text_processor.structure.merge import alias_of as of
    return of(name)


def display(name: str) -> str:
    """ The name for the CSV: OCR line breaks repaired (`Jean-Bap, tisse` -> `Jean-Baptisse`), an all-caps signature
        in title case (`F.-D. DE KEERSMAECKER` -> `F.-D. De Keersmaecker`). The JSON keeps the text as written. """
    from src.processors.text_processor.structure.merge import repair

    name = re.sub(r"\s+", " ", firm_suffix(repair(name))).strip()
    if name.isupper():
        name = re.sub(r"[A-ZÀ-Ý]{2,}", lambda m: m.group(0).capitalize(), name)
    return name


def shares_total(shares: list) -> str:
    """ The sum of the shares when every quantity starts with digits (`50 actions`), else empty. """
    numbers = []
    for v in shares:
        m = re.match(r"\s*(\d[\d.,  ]*)", v.get("text", ""))
        if not m:
            return ""
        numbers.append(int(re.sub(r"\D", "", m.group(1))))
    return str(sum(numbers)) if numbers else ""


OCCURRENCE_FIELDS = ("title", "occupation", "role", "distinctions", "city", "city_qualifier", "street_address", "country", "shares",
                     "votes", "security", "share_value", "married_name", "resolved_by", "possible_persons")


def occurrences(deed, linked: dict) -> dict[int, list[dict]]:
    """ actor id -> its occurrences: the name, section, roles and only the attributes linked at that spot. """
    out: dict[int, list[dict]] = {}
    for i, m in enumerate(linked["mentions"]):
        occ = {"name": evidence(deed, m["name"]), "section": m.get("section"), "roles": m.get("roles", [])}
        occ.update({k: evidence(deed, m[k]) for k in OCCURRENCE_FIELDS if m.get(k)})
        out.setdefault(linked["index"][i], []).append(occ)
    return out


def raw_json(deed, linked: dict, entities_file: str | None = None) -> dict:
    """ The internal record (offsets and full evidence everywhere); deed_json makes the readable layout of it. """
    header = deed.text[deed.header[0]:deed.header[1]] if deed.header else None
    record = acts.deed_record(deed.text, linked.get("sections", []), header, deed.deed_number, linked["persons"],
                              linked["company"])
    persons = {p["id"]: p for p in linked["persons"]}

    def add_role(pid, role):
        p = persons.get(pid)
        if p is not None and role not in p["roles"]:
            p["roles"] = [r for r in p["roles"] if r != "mentioned"] + [role]

    def add_position(pid, text):
        p = persons.get(pid)
        if p is not None and text and text not in {v.get("text") for v in p.get("role", [])}:
            p.setdefault("role", []).append({"text": text})

    for x in record["annexes"]:  # the procurations' parties, legalising judges and receveurs on the actors
        add_role(x.get("grantor"), "grantor")
        for m in x.get("mandataries", []):
            add_role(m, "mandatary")
        if x.get("legalisation"):
            add_position(x["legalisation"].get("by_id"), x["legalisation"].get("function"))
    # the receveur of a registration is no actor of interest (domain review): left out unless he has another role
    receveurs = {reg.get("receveur_id") for reg in [record.get("registration")] +
                 [x.get("registration") for x in record["annexes"]] + [c.get("registration") for c in record["cited_acts"]]
                 + [m.get("registration") for m in record.get("meetings", [])] if reg and reg.get("receveur_id") is not None}
    record.update({"year": deed.year, "deed_key": f"{deed.year}-{deed.deed_number}" if deed.year and deed.deed_number
                   else None, "title": deed.title, "publication": deed.publication, "source": deed.source_file,
                   "entities_file": entities_file,
                   "pages": sorted({p.get("page") for p in deed.pieces if p.get("page") is not None}),
                   "scans": sorted({p.get("scan_index") for p in deed.pieces if p.get("scan_index") is not None}),
                   "sections": linked.get("sections", [])})
    warnings = list(deed.warnings)
    if record["deposit"] is None and deed.source_file:  # mandatory (the court had it published); registration was not
        warnings.append("no deposit of the deed found")
    record["warnings"] = warnings
    consumed, statutes_span = record.pop("consumed"), record.pop("statutes_span")
    record.pop("passages", None)
    inventory_span = record.pop("inventory_span")
    deed_spans = [(x["start"], x["end"]) for x in linked.get("sections", []) if x["label"] == "deed"]
    clauses = clauses_of.read(deed.text, deed_spans[0] if deed_spans else (0, len(deed.text)), statutes_span,
                            (record.get("date") or {}).get("iso"), linked["persons"])
    consumed = sorted(consumed + clauses["spans"])
    seat = clauses["seat"]
    if (seat.get("at") or {}).get("id") is not None:
        add_role(seat["at"]["id"], "seat host")
    for t in seat.get("transfers", []):
        if (t.get("to") or {}).get("id") is not None:
            add_role(t["to"]["id"], "seat host")
        if (t.get("from") or {}).get("id") is not None:
            add_role(t["from"]["id"], "former seat host")
    inside = lambda e, span: span[0] <= e["start"] < span[1]
    statutes, inventory, review = {}, {}, []
    for e in linked["unlinked"]:
        if any(a < e["end"] and e["start"] < b for a, b in consumed):
            continue  # its information is in a structured field (date, registration, deposit, cited act, annex …)
        annex = next((x for x in record["annexes"] if inside(e, (x["start"], x["end"]))), None)
        if annex is not None:
            annex.setdefault("other", []).append(evidence(deed, e))
        elif statutes_span and inside(e, statutes_span) or inventory_span and inside(e, inventory_span):
            group = (statutes if statutes_span and inside(e, statutes_span) else inventory).setdefault(e["label"], {})
            item = group.setdefault(e["text"], {"text": e["text"], "count": 0, "offsets": []})
            item["count"] += 1
            item["offsets"].append(e["start"])
        else:
            review.append(evidence(deed, e))
    company = {k: evidence(deed, v) for k, v in linked["company"].items()}
    titled = acts.title_company(deed.title)  # the Moniteur title is authoritative for the company it names
    if titled.get("name"):
        company["name"] = {"text": titled["name"], "from": "title"}
    if titled.get("legal_form") and not company.get("legal_form"):
        company["legal_form"] = {"text": titled["legal_form"], "from": "title"}
    if not company.get("legal_form"):  # the form the deed gives its company: `Il est formé … une société en nom
        # collectif`, `Eene associatie in gezamentlijken naam onder de firma`, `au nom de la Société en nom collectif X`
        body = BODY_FORM.search(deed.text)
        if body:
            company["legal_form"] = {"text": body.group(1) or body.group(2) or body.group(3), "from": "deed"}
    if titled.get("seats"):
        if not company.get("seat"):
            company["seat"] = {"text": titled["seats"][0], "from": "title"}
        if len(titled["seats"]) > 1:
            company["seats"] = titled["seats"]
    if titled.get("object"):
        company["object"] = titled["object"]
    for r in linked["persons"]:  # every mention signs a registration: a receveur, also when no registration was read
        starts = [m["start"] for m in r.get("mentions", []) if "start" in m]
        if r["type"] == "person" and starts and all(RECEVEUR_CUE.search(deed.text[max(0, x - 200):x]) for x in starts):
            receveurs.add(r["id"])
    occ = occurrences(deed, linked)
    actors = [{**{k: evidence(deed, v) for k, v in r.items() if k != "mentions"}, "mentions": occ.get(r["id"], [])}
              for r in linked["persons"] if not (r["id"] in receveurs
                                                 and set(r["roles"]) <= {"official", "signatory", "mentioned"})]
    return {"file_id": deed.id, "deed": record, "company": company, "actors": actors,
            "statutes": {label: sorted(items.values(), key=lambda x: -x["count"]) for label, items in statutes.items()},
            "inventory": {label: sorted(items.values(), key=lambda x: -x["count"]) for label, items in inventory.items()},
            "review": review, "consumed": consumed, "clauses": clauses}


def prune(v):
    """ The value without empty fields (None, "", [], {}), recursively; False and 0 stay. """
    if isinstance(v, dict):
        out = {k: prune(x) for k, x in v.items()}
        return {k: x for k, x in out.items() if x not in (None, "", [], {})}
    if isinstance(v, list):
        return [x for x in (prune(x) for x in v) if x not in (None, "", [], {})]
    return v


ACTOR_TEXT = ("title", "gender", "occupation", "role", "distinctions", "city", "city_qualifier", "street_address",
              "arrondissement", "province", "country", "shares",
              "votes", "security", "share_value", "married_name")
RELATIONS = ("represented_by", "represents", "member_of", "widow_of", "possible_persons")


LEADING_FORM = re.compile(r"(?i)^(?:la\s+|le\s+|de\s+)?((?:soci[ée]t[ée]|association)\s+(?:en\s+commandite(?:\s+simple|"
                          r"\s+par\s+actions)?|en\s+nom\s+collectif|anonyme|coopérative|civile|en\s+participation)|"
                          r"naamlooze\s+vennootschap|vennootschap\s+onder\s+firma|commanditaire\s+vennootschap)"
                          r"\s*[,:]?\s*(?:(?:dite|dénommée|sous\s+la\s+(?:raison|firme|dénomination)(?:\s+sociale)?)\s+)?[«\"“]?\s*")


# the company's earlier name, in the act that constituted it (`la Société …, constituée par acte …, sous la firme « X »`)
# or in the change of name (`la raison sociale sera à l'avenir « Y »` names the new one, the title's)
# a new firm name: `A l'article 1er. La raison sociale : Maurice Courtain et Cle est remplacée par celle de : Emile
# Richard et Cle ;`, `la firme X sera désormais remplacée par celle de Y`
RENAMED = re.compile(r"(?i)\b(?:raison\s+sociale|firme|dénomination)\s*:?\s*(?P<old>[«\"“]?(?-i:[A-ZÀ-Ý])[^;:\n]{2,80}?)\s+"
                     r"(?:est|sera)\s+(?:désormais\s+)?remplacée\s+par\s+celle\s+de\s*:?\s*"
                     r"(?P<new>[«\"“]?(?-i:[A-ZÀ-Ý])[^;\n]{2,80}?)\s*(?:[;\n]|\.\s)")
FORMER_NAME = re.compile(r"(?i)\bconstituée?\b[^;\n]{0,220}?\bsous\s+la\s+(?:firme|raison(?:\s+sociale)?|dénomination)"
                         r"(?:\s+de)?\s*:?\s*[«\"“]?\s*$|\b(?:ancienne|précédente)\s+(?:firme|raison\s+sociale|dénomination)"
                         r"\s*:?\s*[«\"“]?\s*$")


OWN_NAME = re.compile(r"(?i)\b(?:prend|prendra|aura|a|porte|portera)\s+(?:pour\s+)?(?:la\s+)?(?:firme|raison(?:\s+sociale)?|"
                      r"dénomination)\s*:?\s*[«\"“]?\s*")


def names_raw(actor: dict) -> str:
    return split_legal_form(re.sub(r"\s+", " ", actor["name"]["text"]).strip())[1]


def split_legal_form(name: str) -> tuple[str | None, str]:
    """ (legal form, name) of a firm: `Société en commandite A. Cabany et Cie` -> (`société en commandite`,
        `A. Cabany et Cie`); the name unchanged when no form leads it or nothing would be left. """
    m = LEADING_FORM.match(name)
    rest = name[m.end():].strip(" »\"”") if m else ""
    if not m or len(rest) < 2:
        return None, name
    return re.sub(r"\s+", " ", m.group(1)).lower(), rest


# a function in a company is no part played in the deed: it goes to positions_in (with appointed / left / in office)
FUNCTION_ROLES = {"administrator", "auditor", "director", "manager", "liquidator", "partner", "retiring partner",
                  "incoming partner"}


def collective_mentions(actors: list[dict]) -> set:
    """ Actors that are a plural reference to others, not a person: `MM. Devillez` (honorific in the plural, the
        surname only) when two or more other persons have that surname, and nothing else is known of it. """
    from src.processors.text_processor.structure.merge import parse_name
    surnames: dict[str, int] = {}
    for a in actors:
        if a["type"] == "person":
            key = parse_name(a["name"]["text"])["surname"]
            surnames[key] = surnames.get(key, 0) + 1
    out = set()
    for a in actors:
        title = (a.get("title") or {}).get("text", "") if isinstance(a.get("title"), dict) else ""
        name = a["name"]["text"].strip()
        if a["type"] == "person" and re.fullmatch(r"(?i)mm\.?|messieurs|mmes\.?|mesdames", title.strip()) \
                and len(name.split()) == 1 and surnames.get(parse_name(name)["surname"], 0) >= 3 \
                and set(a.get("roles") or ["mentioned"]) <= {"mentioned"} \
                and not any(a.get(k) for k in ("represented_by", "represents", "member_of", "relatives", "positions")):
            out.add(a["id"])
    return out


def deed_roles(roles):
    """ The parts an actor plays in the deed: the roles without the functions (positions_in), `mentioned` if none. """
    out = [r for r in roles or [] if r not in FUNCTION_ROLES and not (r.startswith("former ") and "seat" not in r)]
    return out or ["mentioned"]


ACT_VERB = re.compile(r"(?i)^(?:constitu|modifi|prorog|dissout|transform)")
_FORM = (r"société\s+(?:en\s+nom\s+collectif|anonyme|en\s+commandite(?:\s+(?:simple|par\s+actions))?|coopérative)|"
         r"(?:associatie|maatschappij|vennootschap)\s+in\s+(?:gezamen\w*|samen\w*|gemeene?n?)\s+naam|"
         r"naamlooze\s+(?:vennootschap|maatschappij)|commanditaire\s+vennootschap")
# the form given to the deed's company: after a verb of founding (`Il est formé entre les soussignés une société en
# nom collectif`), or right before its firm (`Eene associatie in gezamentlijken naam onder de firma`, `au nom de la
# Société en nom collectif Bruls-Rigaux`)
BODY_FORM = re.compile(rf"(?i)(?:\b(?:formé|formée|constitué|constituée|forment|constituent|aangegaan|opgericht)\b[^.;]{{0,80}}?"
                       rf"\b(?:une|eene?)\s+({_FORM})|\b(?:une|eene?|la|de)\s+({_FORM})\s*,?\s+(?:onder\s+de\s+firma|sous\s+la\s+"
                       rf"(?:raison|firme|dénomination)|(?-i:[A-ZÀ-Ý]))|\b(?:eene?)\s+({_FORM}))")
# the receveur who signs a registration: `Le receveur, (signé) DE LANGE`, `De ontvanger (geteekend) P. VANDERCLEYER`,
# `Le receveur, Nols`, `perçu par M. le receveur Hancart`, `geregistreerd, boek 132, … door den heer Servranckx`
RECEVEUR_CUE = re.compile(r"(?i)(?:\b(?:l[eé]|den?)\s+(?:receveur|ontvanger)(?:\s+intérimaire|\s+p\.\s*i\.)?\s*,?\s*"
                          r"(?:\(?\s*(?:sign[ée]|geteekend|get\.)\s*\)?\s*,?\s*)?|"
                          r"\b(?:geregistreerd|enregistré)\b[^.]{0,180}?\b(?:door|par)\s+(?:den\s+heer|M\.|Mr\.?|monsieur)\s*)$")


# who made a cited act, named after it: `suivant contrat …, avenu devant le notaire soussigné, le 1er août 1878, par
# les cessionnaires, MM. A, …; B, … et C, …`, `… entre MM. A et B`
CITED_PARTIES = re.compile(r"(?i)\b(?:par|entre|avec)\s+(?:(?:les?|la)\s+[a-zà-ÿ]+\s*,\s*)?(?=(?:MM?|Mmes?|Mlles?)\.?\s)")


def cited_parties(text: str, span, raw: dict) -> list:
    """ The person actors named as the makers of a cited act, in the act's sentence (`…, par les cessionnaires, MM.
        Adolphe Stevenart, …; Henri Stevenart, … et Louis Hardy, …`); not a registration's receveur. """
    if not span:
        return []
    rest = text[span[0]:span[0] + 700]
    end = re.search(r"\n\n|(?<=[a-zà-ÿ0-9)]{2})\.\s+(?=[A-ZÀ-Ý(])|\.$", rest)
    rest = rest[:end.start()] if end else rest
    intro = CITED_PARTIES.search(rest)
    if not intro or re.search(r"(?i)enregistr|receveur", rest[:intro.start()]):
        return []
    a, b = span[0] + intro.end(), span[0] + len(rest)
    out = []
    for x in raw["actors"]:
        starts = [o["name"]["start"] for o in x.get("mentions", []) if isinstance((o.get("name") or {}).get("start"), int)]
        if x["type"] == "person" and any(a <= y < b for y in starts):
            out.append((min(y for y in starts if a <= y < b), x["id"]))
    return [i for _, i in sorted(out)]


def act_owners(text: str, spans: list, raw: dict, itself: set) -> list:
    """ Per cited act: the firm actor id (or `company`, the deed's own) it describes, else None. A firm named right
        before it in the same clause, with no person between (`La Société A. Cabany et Cie, ayant son siège à Malines,
        constituée par acte …`); `La société constituée par acte …` (the deed's company); an act that continues
        the one before (`… et modifiée par acte …`) has its owner. """
    mentions = []  # (start, end, owner) of every name
    for a in raw["actors"]:
        owner = ("company" if a["id"] in itself else a["id"]) if a["type"] == "organisation" else None
        mentions += [(o["name"]["start"], o["name"]["end"], owner) for o in a.get("mentions", [])
                     if isinstance((o.get("name") or {}).get("start"), int)]
    name = raw["company"].get("name")
    if isinstance(name, dict) and isinstance(name.get("start"), int):
        mentions.append((name["start"], name["end"], "company"))
    out, last = [], (None, None)
    for span in spans:
        owner = None
        if span and ACT_VERB.match(text[span[0]:span[0] + 12]):
            at = span[0]
            if last[1] is not None and re.fullmatch(r"[\s,]*(?:et\s+)?", text[last[1]:at]):
                owner = last[0]
            else:
                back = text[max(0, at - 250):at]
                cut = max([m.end() for m in re.finditer(r";|\n\n|(?<=[a-zà-ÿ0-9]{2})\.\s+(?=[A-ZÀ-Ý])", back)] + [0])
                floor = at - len(back) + cut
                before = [m for m in mentions if floor <= m[1] <= at]
                nearest = max(before, key=lambda m: m[1]) if before else None
                if nearest is not None:
                    owner = nearest[2]  # None when the nearest name is a person's
                elif re.search(r"(?i)\bsociété\s*,?\s*$", back):
                    owner = "company"
        out.append(owner)
        last = (owner, span[1]) if span else (None, None)
    return out


def to_count(text):
    """ A count as a number (`2,500 actions` -> 2500, `onze mille actions` -> 11000), else the text. """
    if not text:
        return None
    m = re.match(r"\s*(\d[\d.,  ]*)", text)
    if m:
        return int(re.sub(r"\D", "", m.group(1)))
    n, _ = acts.leading_number(text)
    return n if n is not None else text


def company_layout(raw: dict, company: dict, d: dict, ev, ref, text: str, own_roles: list) -> dict:
    """ The company in the order of the statutes: roles (its part when it acts in its own deed), legal form, name, seat, object, term, capital, shares; the
        statute clauses (statutes.py) first, the NER / title values as the fallback. seat = {street, house_number, city,
        arrondissement, province, country, at, transfers}; capital and nominal values {amount, currency}; shares
        [{class, count, nominal_value, allocation [{for, count, paid_up, to}]}]. """
    from src.utils.gliner_utils.conventions import split_amount

    clauses = raw["clauses"]
    t = dict(clauses["term"])
    dur = company.get("duration")  # GLiNER time_period after `durée`: only the company's own duration
    if not t.get("duration") and dur and re.search(r"(?i)société", text[max(0, dur["start"] - 80):dur["start"]]) \
            and not clauses_of.NOT_COMPANY.search(text[max(0, dur["start"] - 80):dur["start"]]):
        t["duration"] = ev(dur)
    s = clauses["seat"]
    person = lambda x: (ref(x["id"]) if "id" in x else x) if x else None
    street, number = split_street(s.get("address"))
    seat = {"street": street, "house_number": number, "city": s.get("city") or ev(company.get("seat"))}
    if s.get("city"):
        seat.update({k: s.get(k) for k in ("arrondissement", "province", "country")})
    elif company.get("seat_qualifier"):
        q = company["seat_qualifier"].get("text") if isinstance(company["seat_qualifier"], dict) else company["seat_qualifier"]
        parts = clauses_of.place_parts(f"({q})")
        seat.update(parts or {"qualifier": q})
    seat.update({"at": person(s.get("at")),
                 "transfers": [{"seat": x.get("seat"), "from": person(x.get("from")), "to": person(x.get("to"))}
                               for x in s.get("transfers", [])]})
    capital = company.get("capital") or []
    first_capital = capital[0] if capital else None
    value_text = lambda v: v.get("text") if isinstance(v, dict) else v
    securities = list(d.get("securities", []))
    if not securities and company.get("share_count"):
        securities = [{"security": re.sub(r"^[\d.,  ]+", "", value_text(company["share_count"])).strip() or None,
                       "count": value_text(company["share_count"]), "nominal_value": value_text(company.get("share_value"))}]
    shares = []
    for x in securities:
        shares.append({"class": x.get("security"), "count": to_count(x.get("count")),
                       "nominal_value": split_amount(x.get("nominal_value") or (value_text(company.get("share_value"))
                                                                               if not shares else None)),
                       "issued": x.get("issued"),
                       "allocation": [{"for": al["for"], "count": to_count(al.get("count")), "paid_up": al.get("paid_up"),
                                       "to": [ref(i) for i in al["to"]] if isinstance(al["to"], list) else al["to"]}
                                      for al in x.get("allocation", [])]})
    cname = ev(company.get("name"))
    out = {"roles": own_roles, "legal_form": ev(company.get("legal_form")),
           "name": firm_suffix(cname) if isinstance(cname, str) else cname,
           "seat": seat, "seats": company.get("seats") or ([seat["city"]] + s["others"] if s.get("others") else None),
           "object": clauses["object"] or company.get("object"), "term": t,
           "capital": split_amount(value_text(first_capital)), "shares": shares,
           **{k: clauses.get(k) for k in ("financial_year_end", "general_meeting", "profit_distribution", "voting_rights")}}
    known = {"name", "legal_form", "seat", "seat_qualifier", "seats", "object", "duration", "capital", "capital_category",
             "share_count", "share_value"}
    out.update({k: ev(v) for k, v in company.items() if k not in known})  # anything else, after the statutes' order
    return out


def layout(deed, linked: dict, entities_file: str | None = None) -> dict:
    """ The readable deed record: file, deed (what it does, when, where, before whom, registration, deposit), company,
        actors (a summary each, the evidence in their occurrences), cited acts, annexes, the leftover entities
        (statutes, inventory, review), the layout elements the evidence refers to, and processing details. Empty
        fields are left out. Evidence = {text, start, end, confidence, element}; `elements` gives page, scan,
        layout label and bbox once per element. Dates are {text, iso}; references to actors {id, name}. """
    from src.processors.text_processor.structure.acts import parse_date

    raw = raw_json(deed, linked, entities_file)
    elements: dict[str, dict] = {}

    def element_at(offset):
        src = deed.source(offset) if offset is not None and offset >= 0 else None
        if not src or not src.get("element"):
            return None
        elements.setdefault(src["element"], {"page": src.get("page"), "scan": src.get("scan_index"),
                                             "layout": src.get("layout"), "bbox": src.get("bbox")})
        return src["element"]

    def ev(v):
        """ Compact evidence of an extracted value (or list of them). """
        if isinstance(v, list):
            return [ev(x) for x in v]
        if not isinstance(v, dict) or "start" not in v:
            return v
        out = {"text": v.get("text"), "start": v["start"], "end": v.get("end"),
               "confidence": round(v["confidence"], 3) if isinstance(v.get("confidence"), float) else None,
               "element": element_at(v["start"])}
        if "label" in v:
            out = {"label": v["label"], **out}
        return out

    def located(text):
        """ The element of a passage that is known only by its text (registration, deposit, cited act). """
        return element_at(deed.text.find(text[:60])) if text else None

    names = {a["id"]: split_legal_form(display(a["name"]["text"]))[1] if a["type"] == "organisation"
             else display(a["name"]["text"]) for a in raw["actors"]}
    # a firm that is the company the deed is about (`Ruys et Compagnie` in its own modification) is no separate actor:
    # references to it point to the company
    from src.processors.text_processor.structure.merge import firm_key
    cname = (raw["company"].get("name") or {}).get("text") if isinstance(raw["company"].get("name"), dict) else None
    itself = {a["id"] for a in raw["actors"] if a["type"] == "organisation" and cname
              and firm_key(a["name"]["text"]) == firm_key(cname)}
    header_end = len(deed.title or "") + 12 if deed.header is None else deed.header[1]
    for a in raw["actors"]:  # `Société anonyme Ferd. Lousbergs`: a name only in the title is the company's, no actor
        starts = [(m.get("name") or {}).get("start") for m in a.get("mentions", [])]
        starts = [x for x in starts if x is not None]
        if cname and starts and max(starts) < header_end and a["name"]["text"] in cname and not \
                (set(a.get("roles", [])) - {"mentioned"}):
            itself.add(a["id"])
    for a in raw["actors"]:  # `Elle prend la firme Boland, Kupper et Cie`: the company's own name, no other firm
        if a["type"] != "organisation" or a["id"] in itself or not cname or set(a.get("roles", [])) - {"mentioned"}:
            continue
        for m in a.get("mentions", []):
            at, end = (m.get("name") or {}).get("start"), (m.get("name") or {}).get("end")
            cue = OWN_NAME.search(deed.text[max(0, at - 80):at]) if at is not None else None
            if cue and firm_key(cname) in firm_key(deed.text[at - 80 + cue.end() if at >= 80 else cue.end():end]):
                itself.add(a["id"])
                break
    former = []  # `constituée par acte … sous la firme « L. Poncelet-Poncelet et Cie »`: the company's earlier name
    if cname and (raw["deed"].get("act_type") or "") != "constitution":
        for a in raw["actors"]:
            if a["type"] != "organisation" or a["id"] in itself or set(a.get("roles", [])) - {"mentioned"}:
                continue
            for m in a.get("mentions", []):
                at = (m.get("name") or {}).get("start")
                if at is not None and FORMER_NAME.search(deed.text[max(0, at - 260):at]):
                    former.append(names_raw(a))
                    itself.add(a["id"])
                    break
    renamed = RENAMED.search(deed.text)  # `La raison sociale : X est remplacée par celle de : Y`: Y now, X before
    if renamed and cname:
        old_name, new_name = (firm_suffix(x.strip(" «»\"“”,")) for x in renamed.group("old", "new"))
        if firm_key(old_name) == firm_key(cname) or firm_key(new_name) == firm_key(cname):
            former.append(old_name)
            itself |= {a["id"] for a in raw["actors"] if a["type"] == "organisation"
                       and firm_key(a["name"]["text"]) in (firm_key(old_name), firm_key(new_name))}
            cname = new_name
    ref = lambda i: ({"id": "company", "name": cname} if i in itself else {"id": i, "name": names[i]}) \
        if i in names else None
    date = lambda iso, text: {"text": text, "iso": iso} if iso else None
    when = lambda text: date(*parse_date(text or ""))

    def registration(r):
        if not r:
            return None
        # the office (`Bruxelles (Sud)`: large cities had several); fee and receveur left out (domain review)
        return {"office": r.get("place"), "date": when(r.get("text")) or date(r.get("date"), None),
                "reference": r.get("reference"), "text": r.get("text"), "element": located(r.get("text"))}

    d = raw["deed"]
    pub = d.get("publication") or {}
    _, pub_text = parse_date(pub.get("text", ""))
    deed_part = {
        "deed_key": d.get("deed_key"), "year": d.get("year"), "deed_number": d.get("deed_number"),
        "title": d.get("title"),
        "publication": {"date": date(pub.get("date"), pub_text), "moniteur_pages": pub.get("pages"),
                        "text": pub.get("text")},
        "event": {"type": d.get("act_type"), "secondary": d.get("secondary_acts")},
        "form": d.get("form"), "document": d.get("document"), "date": d.get("date"), "place": d.get("place"), "notary": ref(d.get("notary")),
        "registration": registration(d.get("registration")),
        "deposit": d.get("deposit") and {"court": d["deposit"].get("court"),
                                         "date": when(d["deposit"].get("text")) or date(d["deposit"].get("date"), None),
                                         "text": d["deposit"].get("text"), "element": located(d["deposit"].get("text"))},
        "meetings": [{**{k: v for k, v in m.items() if k not in ("chair", "scrutineers", "secretary", "registration")},
                      "chair": ref(m.get("chair")), "secretary": ref(m.get("secretary")),
                      "scrutineers": [ref(x) for x in m.get("scrutineers", [])] or None,
                      "registration": registration(m.get("registration"))} for m in d.get("meetings", [])],
    }
    cited = [{"act": c["act"], "subject": c.get("subject"), "date": date(c.get("date"), c.get("date_text")),
              "notary": c.get("notary"), "form": c.get("form"),
              "parties": [ref(i) for i in cited_parties(deed.text, c.get("at"), raw)] or None,
              "registration": registration(c.get("registration")),
              "text": c.get("text"), "element": located(c.get("text"))} for c in d.get("cited_acts", [])]
    owners = act_owners(deed.text, [c.get("at") for c in d.get("cited_acts", [])], raw, itself)
    firm_acts: dict = {}  # the acts that describe a firm (`La Société X, …, constituée par acte du …`) go to that firm
    for c, owner in zip(cited, owners):
        if owner is not None:
            firm_acts.setdefault(owner, []).append(c)
    cited = [c for c, owner in zip(cited, owners) if owner is None]
    annexes = []
    for x in d.get("annexes", []):
        leg = x.get("legalisation")
        annexes.append({"type": x.get("type"), "notary": ref(x.get("notary")), "date": x.get("date"),
                        "place": x.get("place"), "grantor": ref(x.get("grantor")),
                        "mandataries": [ref(m) for m in x.get("mandataries", [])],
                        "witnesses": [ref(w) for w in x.get("witnesses", [])],
                        "registration": registration(x.get("registration")),
                        "legalisation": leg and {"function": leg.get("function"), "of": leg.get("of"),
                                                 "place": leg.get("place"), "date": date(leg.get("date"), None),
                                                 "by": ref(leg.get("by_id")) or ({"name": leg["by"]} if leg.get("by") else None)},
                        "other": ev(x.get("other", []))})
    company = raw["company"]
    own_roles = [r for a in raw["actors"] if a["id"] in itself for r in a.get("roles", []) if r != "mentioned"]
    company_part = company_layout(raw, company, d, ev, ref, deed.text, list(dict.fromkeys(own_roles)))  # roles: the company acting in its own deed
    if firm_acts.get("company"):
        company_part["acts"] = firm_acts["company"]
    if former:
        company_part["former_names"] = list(dict.fromkeys(former))
    if renamed and cname and former and company_part.get("name"):
        company_part["name"] = cname

    def summary(v):
        if isinstance(v, list):
            return list(dict.fromkeys(x.get("text") if isinstance(x, dict) else x for x in v))
        return v.get("text") if isinstance(v, dict) else v

    # the role notary: the deed's own notaries (its opening formula, its notary, who signs as such) and those of the
    # annexed acts; a notary of a cited act (`constituée par acte avenu devant Me Biar`) is only mentioned
    own_notaries = {x.get("id") if isinstance(x, dict) else x
                    for x in [d.get("notary")] + [y.get("notary") for y in d.get("annexes", [])]}
    def keeps_notary(a):
        if a["id"] in own_notaries or "signatory" in a.get("roles", []):
            return True
        # a co-notary of the opening (`par-devant Me X et Me Y`), not one of a cited act (`acte avenu devant Me X`)
        spans = [(o["name"]["start"], o["name"]["end"]) for o in a.get("mentions", [])
                 if isinstance((o.get("name") or {}).get("start"), int)]
        # `passée devant ledit notaire Pauwels`: a reference back to a notary named before, not the opening formula
        spans = [(x, y) for x, y in spans if not re.search(r"(?i)\b(?:ledit|dudit|audit|susdit|même)\s+notaire\s*$",
                                                           deed.text[max(0, x - 30):x])]
        return any(OWN_NOTARY_AFTER.search(deed.text[y:y + 30])
                   or (OWN_NOTARY_CUE.search(deed.text[max(0, x - 90):x])
                       and not CITED_ACT_CUE.search(deed.text[max(0, x - 90):x])) for x, y in spans)
    officer = {}  # the meetings' officers: a part in the deed (the minutes record their office), no position
    for m in d.get("meetings", []):
        for field, role in (("chair", "meeting chair"), ("secretary", "meeting secretary"), ("scrutineers", "scrutineer")):
            for i in (m.get(field) if isinstance(m.get(field), list) else [m.get(field)]):
                if i is not None:
                    officer.setdefault(i, []).append(role)
    actors = []
    collective = collective_mentions(raw["actors"])
    for a in raw["actors"]:
        if a["id"] in itself or a["id"] in collective:
            continue
        actor = {"id": a["id"], "type": "company" if a["type"] == "organisation" else "person",
                 "name": names[a["id"]], "variants": a.get("name_variants"),
                 "alias": next((x for x in map(alias_of, a.get("name_variants") or []) if x), None),
                 "roles": deed_roles([r for r in a.get("roles", []) if (r != "mentioned" or a["id"] not in officer)
                                      and (r != "notary" or keeps_notary(a))] + officer.get(a["id"], [])),
                 "sections": a.get("sections")}
        for k in ACTOR_TEXT:  # `role` is the corporate position, `title` the honorific (M., Mme, Me)
            # the city by its kind: a person's domicile, a notary's residence, a firm's seat
            key = (a.get("city") or {}).get("kind", "domicile") if k == "city" else k
            actor[{"role": "position", "title": "honorific"}.get(key, key)] = summary(a.get(k))
        if actor.get("share_value"):  # `500 francs` -> {amount: 500, currency: francs}
            from src.utils.gliner_utils.conventions import split_amount
            actor["share_value"] = [split_amount(x) for x in actor["share_value"]]
        street, number = split_street(actor.get("street_address"))  # `rue de Belleville, nº 251` -> street, number
        actor = {k2: v2 for k, v in actor.items()  # in the place of street_address
                 for k2, v2 in ((("street", street), ("house_number", number)) if k == "street_address" else ((k, v),))}
        if actor.get("occupation") and actor["type"] == "person":  # one person: `tous deux négociants` -> `négociant`
            from src.utils.gliner_utils.conventions import singular_occupations
            actor["occupation"] = list(dict.fromkeys(y for x in actor["occupation"] for y in singular_occupations(x)))
        if actor.get("occupation"):  # `négociant` beside `négociant en métal`: the full occupation only
            full = [x.lower() for x in actor["occupation"]]
            actor["occupation"] = [x for x in actor["occupation"]
                                   if not any(y != x.lower() and y.startswith(x.lower() + " ") for y in full)]
        actor["shares_total"] = int(shares_total(a.get("shares", []))) if shares_total(a.get("shares", [])) else None
        actor["conflicts"] = a.get("conflicts")
        actor["contribution"] = raw["clauses"]["contributions"].get(a["id"])
        for k in RELATIONS:
            actor[k] = [ref(i) for i in a.get(k, [])]
        actor["relatives"] = [{"relation": r["relation"], "of": ref(r["of"])} for r in a.get("relatives", [])]
        actor["positions_in"] = [{"position": x["position"], "organisation": {"id": "company", "name": cname}
                                  if x["of"] == "company" else ref(x["of"]), "change": x.get("change")}
                                 for x in a.get("positions", [])]
        if actor.get("position"):  # the words of a function now in positions_in are not repeated
            held = {x["position"] for x in actor["positions_in"]}
            actor["position"] = [x for x in actor["position"] if linker.position_of(x) not in held]
        if a["type"] == "organisation":  # `Société en commandite A. Cabany et Cie`: form and name apart
            actor["legal_form"] = split_legal_form(display(a["name"]["text"]))[0]
            actor["acts"] = firm_acts.get(a["id"], [])
        actor["holdings"] = [{"security": x["security"], "company": ref(x["of"]) if isinstance(x["of"], int)
                              else {"name": x["of"]}} for x in a.get("holdings", [])]
        actor["occurrences"] = [
            {"name": ev(o["name"]), "section": o.get("section"), "roles": o.get("roles"),
             **{{"role": "position", "title": "honorific", "city": (o.get("city") or {}).get("kind", "domicile")}.get(k, k):
                ev(o[k]) for k in OCCURRENCE_FIELDS if k in o and k not in ("resolved_by", "possible_persons")},
             "resolved_by": o.get("resolved_by"),
             "possible_persons": [ref(i) for i in o.get("possible_persons", [])]} for o in a.get("mentions", [])]
        actors.append(actor)

    out = {"file": {"file_id": raw["file_id"], "ocr_file": d.get("source"), "entities_file": d.get("entities_file"),
                    "pages": d.get("pages"), "scans": d.get("scans")},
           "deed": deed_part, "company": company_part, "actors": actors, "cited_acts": cited, "annexes": annexes,
           "statutes": raw["statutes"], "inventory": raw["inventory"], "review": ev(raw["review"]),
           "passages": {f"company.{k}": [ev({"text": deed.text[x:y], "start": x, "end": y}) for x, y in v]
                        for k, v in raw["clauses"]["passages"].items()}}
    out["elements"] = dict(sorted(elements.items()))
    out["processing"] = {"sections": d.get("sections"), "warnings": d.get("warnings"), "consumed": raw["consumed"]}
    return prune(out)


def to_record(full: dict) -> dict:
    """ The database record: the layout without evidence (offsets, confidence, elements, occurrences, raw passages)
        and without the leftover entities (statutes, inventory, review: in the entities file). """
    def values(v, key=None):
        if isinstance(v, list):  # each value once (`réserve` ×5)
            out = [values(x) for x in v]
            return list(dict.fromkeys(out)) if all(isinstance(x, str) for x in out) else out
        if isinstance(v, dict):
            if "text" in v and ("start" in v or set(v) <= {"text", "kind", "start", "end", "from"}):  # an extracted value
                return v["text"]
            drop = {"element"} | ({"text"} if key in ("registration", "deposit", "cited", "publication", "annex") else set())
            return {k: values(x, k) for k, x in v.items() if k not in drop}
        return v
    record = {"file": full.get("file"), "deed": values(full.get("deed", {}))}
    for k in ("registration", "deposit"):
        if k in record["deed"]:
            record["deed"][k] = {x: values(y) for x, y in full["deed"][k].items() if x not in ("text", "element")}
    if "publication" in record["deed"]:
        record["deed"]["publication"].pop("text", None)
    record["company"] = values(full.get("company", {}))
    record["actors"] = [values({k: v for k, v in a.items() if k != "occurrences"}) for a in full.get("actors", [])]
    for a, f in zip(record["actors"], full.get("actors", [])):  # possible persons of unresolved occurrences
        possible = [r for o in f.get("occurrences", []) for r in o.get("possible_persons", [])]
        if possible:
            a["possible_persons"] = list({r["id"]: r for r in possible}.values())
    for owner in record["actors"] + [record["company"]]:  # the acts of a firm: as the deed-level cited acts
        for c in owner.get("acts", []):
            c.pop("text", None)
            c.pop("element", None)
    record["cited_acts"] = [{k: values(v, "registration" if k == "registration" else k) for k, v in c.items()
                             if k not in ("text", "element")} for c in full.get("cited_acts", [])]
    for c, f in zip(record["cited_acts"], full.get("cited_acts", [])):
        if f.get("registration"):
            c["registration"] = {k: values(v) for k, v in f["registration"].items() if k not in ("text", "element")}
    record["annexes"] = []
    for x in full.get("annexes", []):
        annex = {k: values(v) for k, v in x.items() if k not in ("other",)}
        if x.get("registration"):
            annex["registration"] = {k: values(v) for k, v in x["registration"].items() if k not in ("text", "element")}
        record["annexes"].append(annex)
    record["warnings"] = (full.get("processing") or {}).get("warnings")
    return prune(record)


def to_evidence(full: dict, deed, entities: list[dict]) -> dict:
    """ The entities file: elements, sections, the passages of the fields read by pattern, and every entity with its
        offsets, confidence, element and `used_for` (where it went in the record). """
    used: dict[tuple, list] = {}
    # the entity labels an actor field can come from (one span can carry two labels: `Malines` city and organisation)
    field_labels = {"name": {"person", "organization_name"}, "honorific": {"honorific_title"},
                    "occupation": {"occupation", "corporate_position"}, "position": {"corporate_position"},
                    "domicile": {"city"}, "residence": {"city"}, "seat": {"city"}, "street_address": {"street_address"}, "country": {"country"},
                    "shares": {"quantity", "number_of_shares"}, "votes": {"quantity", "number_of_votes"},
                    "security": {"security", "share_class"}, "share_value": {"amount", "share_nominal_value"}}

    def mark(v, purpose, labels=None):  # an entity can serve several actors (`A et B, négociants, …`)
        for x in v if isinstance(v, list) else [v]:
            if isinstance(x, dict) and isinstance(x.get("start"), int):
                spot = used.setdefault((x["start"], x.get("end")), [])
                if (purpose, labels) not in spot:
                    spot.append((purpose, labels))

    for a in full.get("actors", []):
        for o in a.get("occurrences", []):
            for field, v in o.items():
                if field not in ("section", "roles", "resolved_by", "possible_persons"):
                    mark(v, {"actor": a["id"], "field": field}, frozenset(field_labels.get(field, ())) or None)
    for field, v in (full.get("company") or {}).items():
        if isinstance(v, dict) and not isinstance(v.get("start"), int):  # seat {city, …}, term {start, …}
            for k, x in v.items():
                mark(x, {"company": f"{field}.{k}"})
        else:
            mark(v, {"company": field})
    for k, x in enumerate(full.get("annexes", [])):
        for o in x.get("other", []):
            mark(o, f"annex {k}", frozenset([o["label"]]) if o.get("label") else None)
    for kind in ("statutes", "inventory"):
        for label, items in (full.get(kind) or {}).items():
            for item in items:
                for start in item.get("offsets", []):
                    spot = used.setdefault((start, start + len(item["text"])), [])
                    if (kind, frozenset([label])) not in spot:
                        spot.append((kind, frozenset([label])))
    for o in full.get("review", []):
        mark(o, "review", frozenset([o["label"]]) if o.get("label") else None)
    consumed = (full.get("processing") or {}).get("consumed", [])

    def purpose(e):
        spots = used.get((e["start"], e["end"])) or next((p for (a, b), p in used.items() if a == e["start"]), [])
        hit = [p for p, labels in spots if labels is None or e["label"] in labels]
        if not hit:
            return "deed" if any(a < e["end"] and e["start"] < b for a, b in consumed) else "dropped"
        return hit[0] if len(hit) == 1 else hit

    passages = {}
    def passage(path, v):
        if isinstance(v, dict) and v.get("text"):
            passages[path] = {"text": v["text"], **({"element": v["element"]} if v.get("element") else {})}
    d = full.get("deed", {})
    for k in ("registration", "deposit"):
        passage(f"deed.{k}", d.get(k))
    if isinstance(d.get("date"), dict):
        passages["deed.date"] = {"text": d["date"].get("text")}
    for i, c in enumerate((full.get("company") or {}).get("acts", [])):
        passage(f"company.acts[{i}]", c)
    for a in full.get("actors", []):
        for i, c in enumerate(a.get("acts", [])):
            passage(f"actors[{a['id']}].acts[{i}]", c)
    for i, c in enumerate(full.get("cited_acts", [])):
        passage(f"cited_acts[{i}]", c)
        passage(f"cited_acts[{i}].registration", c.get("registration"))
    for i, x in enumerate(full.get("annexes", [])):
        passage(f"annexes[{i}].registration", x.get("registration"))
    for a in full.get("actors", []):  # values read by pattern on an occurrence (distinctions)
        for o in a.get("occurrences", []):
            for v in o.get("distinctions", []):
                passages.setdefault(f"actors[{a['id']}].distinctions", []).append(
                    {k: v[k] for k in ("text", "start", "end", "element") if k in v})
    for path, items in (full.get("passages") or {}).items():  # statute clauses (object, term, seat, contributions)
        passages[path] = [{k: x[k] for k in ("text", "start", "end", "element") if k in x} for x in items]
    elements = dict(full.get("elements") or {})
    out = []
    for e in entities:
        src = deed.source(e["start"]) or {}
        if src.get("element"):
            elements.setdefault(src["element"], {"page": src.get("page"), "scan": src.get("scan_index"),
                                                 "layout": src.get("layout"), "bbox": src.get("bbox")})
        item = {"label": e["label"], "text": e["text"], "start": e["start"], "end": e["end"],
                "confidence": round(e["confidence"], 3) if isinstance(e.get("confidence"), float) else e.get("confidence"),
                "element": src.get("element"), "rule": e.get("rule"), "used_for": purpose(e),
                "ner": e.get("ner")}  # the model's span(s), when a post-step widened or relabelled it
        out.append({k: v for k, v in item.items() if v is not None})
    return {"file_id": (full.get("file") or {}).get("file_id"), "ocr_file": (full.get("file") or {}).get("ocr_file"),
            "elements": dict(sorted(elements.items())), "sections": (full.get("processing") or {}).get("sections"),
            "passages": passages, "entities": out}


def build(deed, linked: dict, entities: list[dict], entities_file: str | None = None) -> tuple[dict, dict]:
    """ (database record for <id>.ner.json, evidence for <id>.entities.json). """
    full = layout(deed, linked, entities_file)
    return suffixed(to_record(full)), to_evidence(full, deed, entities)


def deed_json(deed, linked: dict, entities_file: str | None = None) -> dict:
    """ The database record only (gold mode: no entities file). """
    return suffixed(to_record(layout(deed, linked, entities_file)))


def suffixed(record):
    """ The firm names with `et Cie` as written, not as the OCR read it (`et C. 16`): every `name` in the record. """
    if isinstance(record, dict):
        return {k: (firm_suffix(v) if k in ("name", "former_names") and isinstance(v, str) else
                    [firm_suffix(x) if isinstance(x, str) else suffixed(x) for x in v] if k == "former_names" and
                    isinstance(v, list) else suffixed(v)) for k, v in record.items()}
    if isinstance(record, list):
        return [suffixed(x) for x in record]
    return record


def deed_row(d: dict) -> dict:
    """ The deed keys of the CSV (the deed details are in the JSON). """
    deed, company = d.get("deed", {}), d.get("company", {})
    return {"file_id": d["file"]["file_id"], "deed_number": deed.get("deed_number", ""),
            "deed_date": (deed.get("date") or {}).get("iso", ""), "event": (deed.get("event") or {}).get("type", ""),
            "company": company.get("name", "")}


def acts_text(acts_: list | None) -> str:
    """ `constitution 1864-09-27 (Michiels) | modification 1872-03-30 (Michiels)` """
    return " | ".join(" ".join(x for x in (c.get("act"), (c.get("date") or {}).get("iso"),
                                           f"({c['notary']})" if c.get("notary") else None) if x) for c in acts_ or [])


def actor_rows(d: dict) -> list[dict]:
    """ One row per actor: the company the deed is about first, then every person and firm (the record's fields). """
    company = d.get("company", {})
    rows = [{"actor_id": "company", "actor_type": "company",
             "name": company.get("name") or "(company not named in the text)",
             "roles": " | ".join(company.get("roles", [])),
             "seat": (company.get("seat") or {}).get("city", ""),
             **{k: (company.get("seat") or {}).get(c, "") for k, c in
                (("city_qualifier", "qualifier"), ("street", "street"), ("house_number", "house_number"),
                 ("arrondissement", "arrondissement"), ("province", "province"), ("country", "country"))},
             "sections": "deed",
             "object": company.get("object", ""), "term_duration": (company.get("term") or {}).get("duration", ""),
             "term_start": ((company.get("term") or {}).get("start") or {}).get("iso", ""),
             "term_end": ((company.get("term") or {}).get("end") or {}).get("iso", ""),
             "seat_at": ((company.get("seat") or {}).get("at") or {}).get("name", ""),
             "legal_form": company.get("legal_form", ""), "acts": acts_text(company.get("acts")),
             "financial_year_end": (company.get("financial_year_end") or {}).get("text", ""),
             "general_meeting": (company.get("general_meeting") or {}).get("text", ""),
             "profit_distribution": " | ".join(x if isinstance(x, str) else f"{x['text']}: " + "; ".join(x["items"])
                                               for x in company.get("profit_distribution", [])),
             "voting_rights": company.get("voting_rights", "")}]
    names = lambda refs: " | ".join(r.get("name", "") for r in refs or [])
    for a in d.get("actors", []):
        joined = lambda k: " | ".join(a[k]) if isinstance(a.get(k), list) else str(a.get(k, ""))
        rows.append({"actor_id": a["id"], "actor_type": a["type"], "name": a["name"], "alias": a.get("alias") or "", "name_variants": joined("variants"),
                     "legal_form": a.get("legal_form", ""), "acts": acts_text(a.get("acts")),
                     **{k: joined(k) for k in ("roles", "honorific", "gender", "occupation", "position",
                                               "distinctions", "domicile", "residence", "seat", "city_qualifier",
                                               "street", "house_number", "arrondissement", "province", "country",
                                               "shares", "shares_total", "votes", "married_name", "sections")},
                     "positions_in": " | ".join(f"{x['position']} of {x['organisation'].get('name') or 'the company'}"
                                                + (f" ({x['change']})" if x.get("change") else "")
                                                for x in a.get("positions_in", [])),
                     "relatives": " | ".join(f"{r['relation']} of {r['of']['name']}" for r in a.get("relatives", [])),
                     "holdings": " | ".join(f"{x['security']} of {x['company']['name']}" for x in a.get("holdings", [])),
                     "contribution": " | ".join(f"{x['amount']} {x.get('currency', '')}".strip() if "amount" in x
                                                else x.get("description", "") for x in a.get("contribution", [])),
                     **{f: names(a.get(f)) for f in ("represented_by", "represents", "member_of", "widow_of",
                                                       "possible_persons")}})
    return rows


def write(out: Path, deeds_json: list[dict]) -> None:
    """ `<out>/<file_id>/<file_id>.ner.json`, `.entities.json` and `.actors.csv` per deed. """
    for d in deeds_json:
        file_id = d["file"]["file_id"]
        folder = out / file_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{file_id}.ner.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        deed = deed_row(d)
        with open(folder / f"{file_id}.actors.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, DEED_COLUMNS + ACTOR_COLUMNS)
            w.writeheader()
            for row in actor_rows(d):
                w.writerow({**deed, **row})


def labelstudio_task(text: str, entities: list[dict], linked: dict, data: dict | None = None) -> dict:
    """ A Label Studio task with the entities and the party links as a prediction (relations from the party's name
        to its attributes), so the links can be corrected by hand. """
    ids, result = {}, []
    for e in entities:
        rid = uuid.uuid4().hex[:10]
        ids[(e["start"], e["end"], e["label"])] = rid
        result.append({"id": rid, "type": "labels", "from_name": "label", "to_name": "text",
                       "value": {"start": e["start"], "end": e["end"], "text": e["text"], "labels": [e["label"]]}})
    by_span = {(s, e): rid for (s, e, _), rid in ids.items()}
    for party in linked["mentions"]:
        head = by_span.get((party["name"]["start"], party["name"]["end"]))
        for field, relation in RELATION_OF.items():
            values = party.get(field)
            for v in values if isinstance(values, list) else [values] if values else []:
                if not isinstance(v, dict) or "start" not in v:
                    continue  # a value without a span in the text (a signer's heading role)
                tail = by_span.get((v["start"], v["end"]))
                if head and tail:
                    result.append({"type": "relation", "from_id": head, "to_id": tail, "direction": "right",
                                   "labels": [relation]})
    return {"data": {"text": text, **(data or {})}, "predictions": [{"model_version": "linker-v1", "result": result}]}
