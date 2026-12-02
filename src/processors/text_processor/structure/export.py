""" Deed records out: per deed a folder `<out>/<file_id>/` with `<file_id>_NER.json` and `<file_id>.csv`, and Label Studio
    tasks with the entities and the linker's links pre-filled as relations (the hand-checked evaluation set).

    JSON (empty fields left out), top-down:
      file        file_id (the OCR record), ocr_file, entities_file (the complete NER output), pages, scans
      deed        deed_number (Moniteur), title, publication, act {type, secondary}, form, date, place, notary,
                  registration and deposit of the deed itself
      company     the company the deed is about (role: founded / dissolved company), as extracted
      actors      persons and firms: id, type, name, variants, roles, honorific, the merged attributes as plain text, relations
                  as {id, name}; `occurrences`: each occurrence of the name with its section, roles and the
                  attributes found at that spot (the evidence)
      cited_acts  earlier acts the deed refers to (act, date, notary, registration)
      annexes     a record per procuration (notary, date, place, grantor, mandatary, witnesses, registration,
                  legalisation, other entities)
      statutes / inventory / review   the NER entities no field holds: in the articles (grouped by label), after
                  the closing formula, and the rest (likely NER errors or rule gaps)
      elements    page, scan, layout label and bbox of every element an evidence refers to
      processing  sections (deed / annex offsets) and warnings
    Evidence = {text, start, end, confidence, element}; dates = {text, iso}; references to actors = {id, name}.

    CSV: one row per actor of the deed, the deed columns first and the same on every row (so the CSVs of many deeds
    stack). The company the deed is about is an actor too (role `founded company`, `dissolved company` or `company`).
    roles: party (listed comparant of the deed), founder (party of a deed that founds the company), contributor
    (apport), liquidator, administrator, auditor (commissaire), director (appointed in the deed), partner (of the
    firm), subscriber, representative, notary, witness, official (registration, legalisation), mentioned (none of
    these). sections: where the actor appears, `deed` and/or `annex: procuration <notary>`. """

import csv
import json
import re
import uuid
from pathlib import Path

from src.processors.text_processor.structure import acts

DEED_COLUMNS = ["file_id", "deed_number", "deed_title", "publication_date", "act_type", "secondary_acts", "form", "deed_date", "deed_place", "notary",
                "registration", "deposit", "cited_acts", "annexes", "warnings", "company", "legal_form", "seat", "seat_qualifier", "capital", "share_count",
                "share_value", "duration"]
ACTOR_COLUMNS = ["actor_id", "actor_type", "actor", "name_variants", "roles", "honorific", "gender", "occupation",
                 "position", "city", "city_qualifier", "street_address", "country", "shares", "shares_total", "votes",
                 "represented_by", "represents", "member_of", "married_name", "widow_of", "possible_persons",
                 "sections", "mentions", "conflicts"]
COMPANY_ROLE = {"constitution": "founded company", "dissolution": "dissolved company"}
RELATION_OF = {"occupation": "has_occupation", "role": "serves_as", "title": "holds_honorific_title",
               "city": "resides_in", "street_address": "resides_at", "shares": "holds_shares", "votes": "holds_votes"}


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


def display(name: str) -> str:
    """ The name for the CSV: OCR line breaks repaired (`Jean-Bap, tisse` -> `Jean-Baptisse`), an all-caps signature
        in title case (`F.-D. DE KEERSMAECKER` -> `F.-D. De Keersmaecker`). The JSON keeps the text as written. """
    from src.processors.text_processor.structure.merge import repair

    name = repair(name)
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


OCCURRENCE_FIELDS = ("title", "occupation", "role", "city", "city_qualifier", "street_address", "country", "shares",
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
    record = acts.deed_record(deed.text, linked.get("sections", []), header, deed.act_number, linked["persons"],
                              linked["company"])
    record.update({"title": deed.title, "publication": deed.publication, "source": deed.source_file,
                   "entities_file": entities_file,
                   "pages": sorted({p.get("page") for p in deed.pieces if p.get("page") is not None}),
                   "scans": sorted({p.get("scan_index") for p in deed.pieces if p.get("scan_index") is not None}),
                   "sections": linked.get("sections", [])})
    warnings = list(deed.warnings)
    if record["registration"] is None and deed.source_file:
        warnings.append("no registration of the deed found")
    record["warnings"] = warnings
    consumed, statutes_span = record.pop("consumed"), record.pop("statutes_span")
    inventory_span = record.pop("inventory_span")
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
    if not company.get("name") and deed.title and not acts.header_act(deed.title):
        company["name"] = {"text": deed.title.strip(" ."), "from": "title"}  # the header names the company
    occ = occurrences(deed, linked)
    actors = [{**{k: evidence(deed, v) for k, v in r.items() if k != "mentions"}, "mentions": occ.get(r["id"], [])}
              for r in linked["persons"]]
    return {"deed_id": deed.id, "deed": record, "company": company, "actors": actors,
            "statutes": {label: sorted(items.values(), key=lambda x: -x["count"]) for label, items in statutes.items()},
            "inventory": {label: sorted(items.values(), key=lambda x: -x["count"]) for label, items in inventory.items()},
            "review": review}


def prune(v):
    """ The value without empty fields (None, "", [], {}), recursively; False and 0 stay. """
    if isinstance(v, dict):
        out = {k: prune(x) for k, x in v.items()}
        return {k: x for k, x in out.items() if x not in (None, "", [], {})}
    if isinstance(v, list):
        return [x for x in (prune(x) for x in v) if x not in (None, "", [], {})]
    return v


ACTOR_TEXT = ("title", "gender", "occupation", "role", "city", "city_qualifier", "street_address", "country", "shares",
              "votes", "security", "share_value", "married_name")
RELATIONS = ("represented_by", "represents", "member_of", "widow_of", "possible_persons")


def deed_json(deed, linked: dict, entities_file: str | None = None) -> dict:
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

    names = {a["id"]: display(a["name"]["text"]) for a in raw["actors"]}
    ref = lambda i: {"id": i, "name": names[i]} if i in names else None
    date = lambda iso, text: {"text": text, "iso": iso} if iso else None
    when = lambda text: date(*parse_date(text or ""))

    def registration(r):
        if not r:
            return None
        return {"place": r.get("place"), "date": when(r.get("text")) or date(r.get("date"), None),
                "reference": r.get("reference"), "fee": r.get("fee"),
                "receveur": ref(r.get("receveur_id")) or ({"name": display(r["receveur"])} if r.get("receveur") else None),
                "text": r.get("text"), "element": located(r.get("text"))}

    d = raw["deed"]
    pub = d.get("publication") or {}
    _, pub_text = parse_date(pub.get("text", ""))
    deed_part = {
        "deed_number": d.get("act_number"), "title": d.get("title"),
        "publication": {"date": date(pub.get("date"), pub_text), "moniteur_pages": pub.get("pages"),
                        "text": pub.get("text")},
        "act": {"type": d.get("act_type"), "secondary": d.get("secondary_acts")},
        "form": d.get("form"), "date": d.get("date"), "place": d.get("place"), "notary": ref(d.get("notary")),
        "registration": registration(d.get("registration")),
        "deposit": d.get("deposit") and {"court": d["deposit"].get("court"),
                                         "date": when(d["deposit"].get("text")) or date(d["deposit"].get("date"), None),
                                         "text": d["deposit"].get("text"), "element": located(d["deposit"].get("text"))},
    }
    cited = [{"act": c["act"], "date": date(c.get("date"), c.get("date_text")), "notary": c.get("notary"),
              "private": c.get("private") or None, "registration": registration(c.get("registration")),
              "text": c.get("text"), "element": located(c.get("text"))} for c in d.get("cited_acts", [])]
    annexes = []
    for x in d.get("annexes", []):
        leg = x.get("legalisation")
        annexes.append({"type": x.get("type"), "notary": ref(x.get("notary")), "date": x.get("date"),
                        "place": x.get("place"), "grantor": ref(x.get("grantor")),
                        "mandatary": ref(x.get("mandatary")), "witnesses": [ref(w) for w in x.get("witnesses", [])],
                        "registration": registration(x.get("registration")),
                        "legalisation": leg and {"function": leg.get("function"), "of": leg.get("of"),
                                                 "place": leg.get("place"), "date": date(leg.get("date"), None),
                                                 "by": ref(leg.get("by_id")) or ({"name": leg["by"]} if leg.get("by") else None)},
                        "other": ev(x.get("other", []))})
    company = raw["company"]
    company_part = {"role": COMPANY_ROLE.get(d.get("act_type"), "company"),
                    **{k: ev(v) for k, v in company.items() if k != "header_city"}}

    def summary(v):
        if isinstance(v, list):
            return list(dict.fromkeys(x.get("text") if isinstance(x, dict) else x for x in v))
        return v.get("text") if isinstance(v, dict) else v

    actors = []
    for a in raw["actors"]:
        actor = {"id": a["id"], "type": "company" if a["type"] == "organisation" else "person",
                 "name": names[a["id"]], "variants": a.get("name_variants"), "roles": a.get("roles"),
                 "sections": a.get("sections")}
        for k in ACTOR_TEXT:  # `role` is the corporate position, `title` the honorific (M., Mme, Me)
            actor[{"role": "position", "title": "honorific"}.get(k, k)] = summary(a.get(k))
        actor["shares_total"] = shares_total(a.get("shares", [])) or None
        actor["conflicts"] = a.get("conflicts")
        for k in RELATIONS:
            actor[k] = [ref(i) for i in a.get(k, [])]
        actor["occurrences"] = [
            {"name": ev(o["name"]), "section": o.get("section"), "roles": o.get("roles"),
             **{{"role": "position", "title": "honorific"}.get(k, k): ev(o[k]) for k in OCCURRENCE_FIELDS
                if k in o and k not in ("resolved_by", "possible_persons")},
             "resolved_by": o.get("resolved_by"),
             "possible_persons": [ref(i) for i in o.get("possible_persons", [])]} for o in a.get("mentions", [])]
        actors.append(actor)

    out = {"file": {"file_id": raw["deed_id"], "ocr_file": d.get("source"), "entities_file": d.get("entities_file"),
                    "pages": d.get("pages"), "scans": d.get("scans")},
           "deed": deed_part, "company": company_part, "actors": actors, "cited_acts": cited, "annexes": annexes,
           "statutes": raw["statutes"], "inventory": raw["inventory"], "review": ev(raw["review"])}
    out["elements"] = dict(sorted(elements.items()))
    out["processing"] = {"sections": d.get("sections"), "warnings": d.get("warnings")}
    return prune(out)


def registration_text(reg: dict | None) -> str:
    reg = reg or {}
    receveur = (reg.get("receveur") or {}).get("name")
    return ", ".join(x for x in (reg.get("place"), (reg.get("date") or {}).get("iso"), reg.get("reference"),
                                 f"receveur {receveur}" if receveur else None) if x)


def cited_text(c: dict) -> str:
    """ `constitution 1878-12-20, private; registered Bruxelles (Centre), 1878-12-21, volume 192, …, receveur Gombert` """
    head = ", ".join(x for x in (f"{c['act']} {(c.get('date') or {}).get('iso', '')}".strip(),
                                 "private" if c.get("private") else None,
                                 f"Me {c['notary']}" if c.get("notary") else None) if x)
    reg = registration_text(c.get("registration"))
    return head + (f"; registered {reg}" if reg else "")


def annex_text(x: dict) -> str:
    """ `procuration 1880-02-20 Gand, Me Van Oudenhove: Josse Hooreman -> Auguste Hooreman` """
    head = " ".join(v for v in (x.get("type"), (x.get("date") or {}).get("iso"), x.get("place")) if v)
    notary = (x.get("notary") or {}).get("name")
    who = " -> ".join(v for v in ((x.get("grantor") or {}).get("name"), (x.get("mandatary") or {}).get("name")) if v)
    return head + (f", Me {notary}" if notary else "") + (f": {who}" if who else "")


def deed_row(d: dict) -> dict:
    """ The deed columns of the CSV. """
    deed, company = d["deed"], d.get("company", {})
    dep = deed.get("deposit") or {}
    text = lambda v: flat(v) if not isinstance(v, dict) else v.get("text", "")
    return {"file_id": d["file"]["file_id"], "deed_number": deed.get("deed_number", ""), "deed_title": deed.get("title", ""),
            "publication_date": ((deed.get("publication") or {}).get("date") or {}).get("iso", ""),
            "act_type": (deed.get("act") or {}).get("type", ""),
            "secondary_acts": " | ".join((deed.get("act") or {}).get("secondary", [])), "form": deed.get("form", ""),
            "deed_date": (deed.get("date") or {}).get("iso", ""), "deed_place": deed.get("place", ""),
            "notary": (deed.get("notary") or {}).get("name", ""), "registration": registration_text(deed.get("registration")),
            "deposit": ", ".join(x for x in (dep.get("court"), (dep.get("date") or {}).get("iso")) if x),
            "cited_acts": " || ".join(cited_text(c) for c in d.get("cited_acts", [])),
            "annexes": " || ".join(annex_text(x) for x in d.get("annexes", [])),
            "warnings": " || ".join((d.get("processing") or {}).get("warnings", [])),
            **{k: text(company.get(k)) for k in ("legal_form", "seat", "seat_qualifier", "capital", "share_count",
                                                  "share_value", "duration")},
            "company": text(company.get("name"))}


def actor_rows(d: dict) -> list[dict]:
    """ The actor columns: the company the deed is about first, then every person and firm. """
    company = d.get("company", {})
    text = lambda v: flat(v) if not isinstance(v, dict) else v.get("text", "")
    rows = [{"actor_id": "company", "actor_type": "company",
             "actor": text(company.get("name")) or "(company not named in the text)", "roles": company.get("role", ""),
             "city": text(company.get("seat")), "city_qualifier": text(company.get("seat_qualifier")),
             "sections": "deed"}]
    for a in d.get("actors", []):
        joined = lambda k: " | ".join(a.get(k, [])) if isinstance(a.get(k), list) else (a.get(k) or "")
        rows.append({"actor_id": a["id"], "actor_type": a["type"], "actor": a["name"], "name_variants": joined("variants"),
                     **{k: joined(k) for k in ("roles", "honorific", "gender", "occupation", "position", "city",
                                               "city_qualifier", "street_address", "country", "shares", "votes",
                                               "married_name", "sections")},
                     "shares_total": a.get("shares_total", ""), "mentions": len(a.get("occurrences", [])),
                     "conflicts": json.dumps(a["conflicts"], ensure_ascii=False) if a.get("conflicts") else "",
                     **{f: " | ".join(r["name"] for r in a.get(f, [])) for f in RELATIONS}})
    return rows


def write(out: Path, deeds_json: list[dict]) -> None:
    """ `<out>/<file_id>/<file_id>_NER.json` and `<file_id>.csv` per deed. """
    for d in deeds_json:
        file_id = d["file"]["file_id"]
        folder = out / file_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{file_id}_NER.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        deed = deed_row(d)
        with open(folder / f"{file_id}.csv", "w", newline="", encoding="utf-8") as f:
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
                tail = by_span.get((v["start"], v["end"]))
                if head and tail:
                    result.append({"type": "relation", "from_id": head, "to_id": tail, "direction": "right",
                                   "labels": [relation]})
    return {"data": {"text": text, **(data or {})}, "predictions": [{"model_version": "linker-v1", "result": result}]}
