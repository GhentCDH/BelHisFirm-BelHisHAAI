""" Deed records out: a JSON per deed, flat CSVs (persons.csv, companies.csv), and Label Studio tasks with the
    entities and the linker's links pre-filled as relations (for the hand-checked evaluation set). """

import csv
import json
import re
import uuid
from pathlib import Path

PERSON_COLUMNS = ["deed_id", "act_number", "person_id", "type", "name", "name_variants", "title", "gender", "roles",
                  "occupation", "role", "city", "city_qualifier", "street_address", "country", "shares",
                  "shares_total", "security", "votes", "share_value", "represented_by", "represents", "member_of",
                  "married_name", "widow_of", "possible_persons", "mentions", "conflicts", "pages"]
COMPANY_COLUMNS = ["deed_id", "act_number", "name", "legal_form", "act", "header_city", "seat", "seat_qualifier",
                   "capital", "share_count", "share_value", "duration", "capital_category", "date", "legal_acts",
                   "deed_numbers", "registrations", "pages"]
RELATION_OF = {"occupation": "has_occupation", "role": "serves_as", "title": "holds_honorific_title",
               "city": "resides_in", "street_address": "resides_at", "shares": "holds_shares", "votes": "holds_votes"}


def flat(v) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        return v.get("text", "") if "text" in v else json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return " | ".join(flat(x) for x in v)
    return str(v)


def evidence(deed, v):
    """ A value with the folder and paragraph file it comes from. """
    if isinstance(v, dict) and "start" in v:
        src = deed.source(v["start"])
        return {**v, "folder": src[0], "paragraph": src[1]} if src else v
    if isinstance(v, list):
        return [evidence(deed, x) for x in v]
    return v


def shares_total(shares: list) -> str:
    """ The sum of the shares when every quantity starts with digits (`50 actions`), else empty. """
    numbers = []
    for v in shares:
        m = re.match(r"\s*(\d[\d.,  ]*)", v.get("text", ""))
        if not m:
            return ""
        numbers.append(int(re.sub(r"\D", "", m.group(1))))
    return str(sum(numbers)) if numbers else ""


def deed_json(deed, linked: dict) -> dict:
    return {"deed_id": deed.id, "act_number": deed.act_number, "continued": deed.continued,
            "pages": sorted({p[2] for p in deed.pieces}),
            "company": {k: evidence(deed, v) for k, v in linked["company"].items()},
            "persons": [{k: evidence(deed, v) for k, v in r.items()} for r in linked["persons"]],
            "mentions": [{k: evidence(deed, v) for k, v in r.items()} for r in linked["mentions"]],
            "unlinked": evidence(deed, linked["unlinked"])}


def write(out: Path, deeds_json: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for d in deeds_json:
        (out / f"{d['deed_id']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "persons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, PERSON_COLUMNS)
        w.writeheader()
        for d in deeds_json:
            names = {p["id"]: p["name"]["text"] for p in d["persons"]}
            for r in d["persons"]:
                row = {k: flat(r.get(k)) for k in PERSON_COLUMNS if k in r}
                row.update({"deed_id": d["deed_id"], "act_number": d["act_number"], "pages": " ".join(d["pages"]),
                            "person_id": r["id"], "name_variants": " | ".join(r.get("name_variants", [])),
                            "roles": " | ".join(r.get("roles", [])), "mentions": len(r.get("mentions", [])),
                            "shares_total": shares_total(r.get("shares", [])),
                            "conflicts": json.dumps(r.get("conflicts") or {}, ensure_ascii=False) if r.get("conflicts") else "",
                            **{f: " | ".join(names[k] for k in r.get(f, [])) for f in ("represented_by", "represents",
                                                                                      "member_of", "widow_of",
                                                                                      "possible_persons")}})
                w.writerow(row)
    with open(out / "companies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COMPANY_COLUMNS)
        w.writeheader()
        for d in deeds_json:
            w.writerow({"deed_id": d["deed_id"], "act_number": d["act_number"], "pages": " ".join(d["pages"]),
                        **{k: flat(d["company"].get(k)) for k in COMPANY_COLUMNS if k in d["company"]}})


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
