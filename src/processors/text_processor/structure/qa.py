""" Quality check of a batch of structured deeds: completeness of the deed record and plausibility of the actors,
    per deed and as flags with their text context, so that error classes and their frequency show across a batch
    (not deed by deed).

    uv run python -m src.processors.text_processor.structure.qa <OCR JSON files / folders> --out output/structured/company_deeds

    Reads `<out>/<id>/<id>.ner.json` and `<id>.entities.json` and the deed text (from the OCR JSON). Writes
    `<out>/qa.csv` (one row per deed: metrics and flag counts) and `<out>/qa_flags.md` (every flag with context).
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.processors.text_processor.structure import input as deed_input
from src.processors.text_processor.structure.linker import CLOSING, COMPARANTS
from src.processors.text_processor.structure.merge import compatible, parse_name

PARTICLES = {"de", "van", "der", "den", "du", "des", "le", "la", "ten", "ter", "d'", "t'", "von", "et", "cie", "fils",
             "père", "aîné", "veuve", "vve"}


def context(text: str, start: int, width: int = 90) -> str:
    return text[max(0, start - width):start + width].replace("\n", " ")


def check(deed, record: dict, evidence: dict) -> tuple[dict, list[dict]]:
    """ (metrics, flags) of one deed. """
    text, d, company = deed.text, record.get("deed", {}), record.get("company", {})
    actors = record.get("actors", [])
    first = {}  # actor id -> offset of its first name occurrence
    for e in evidence.get("entities", []):
        for u in e["used_for"] if isinstance(e.get("used_for"), list) else [e.get("used_for")]:
            if isinstance(u, dict) and u.get("field") == "name":
                first.setdefault(u["actor"], e["start"])
    flags = []

    def flag(kind, detail, at=None):
        flags.append({"kind": kind, "detail": detail, "context": context(text, at) if at is not None else ""})

    act = (d.get("event") or {}).get("type")
    if d.get("document") == "balance sheet":  # a published balance sheet (its tables go to another pipeline)
        act = "balance sheet"
    for field, ok in (("act type", act), ("deed date", (d.get("date") or {}).get("iso") or d.get("document") == "balance sheet"),
                      ("deposit", d.get("deposit"))):  # registration was optional (no flag); the deposit was not
        if not ok:
            flag("deed field missing", field)
    if d.get("form") == "public" and d.get("document") == "deed" and not d.get("notary"):
        flag("deed field missing", "notary of a public deed")
    if act == "constitution":
        for field in ("name", "legal_form", "seat", "object", "term"):
            if not company.get(field):
                flag("company field missing", field)

    # parties: the list items of the comparants block against the actors with role party
    m = COMPARANTS.search(text)
    items = 0
    if m:
        closing = CLOSING.search(text, m.end())
        block = text[m.end():closing.start() if closing else len(text)]
        items = len(re.findall(r"(?:^|\n|;)\s*(?:\d{1,2}\s*(?:°|º|\^\s*\{?\s*(?:o|\\circ)\s*\}?)|[A-Z]\.)\s*(?:M|MM|Mme|Mlle|La|Le)\b",
                               block))
    parties = [a for a in actors if "party" in a.get("roles", [])]
    if items and len(parties) < items:
        flag("parties fewer than list items", f"{len(parties)} parties, {items} list items", m.end() if m else None)

    # shares: subscriptions against the shares created
    for sec in company.get("shares", []):
        count = sec.get("count") if isinstance(sec.get("count"), int) else None
        allotted = sum(a["count"] for a in sec.get("allocation", []) if isinstance(a.get("count"), int))
        if count and allotted and allotted != count:
            flag("allocation does not add up", f"{allotted} allotted of {count} {sec.get('class')}")
        subscribed = sum(a.get("shares_total") or 0 for a in actors if "subscriber" in a.get("roles", []))
        sub = next((a for a in sec.get("allocation", []) if a["for"] == "subscription"), None)
        if sub and isinstance(sub.get("count"), int) and subscribed != sub["count"]:
            flag("subscriptions do not add up", f"{subscribed} subscribed by actors of {sub['count']}")

    # actors
    names_at = {e["start"] for e in evidence.get("entities", []) if e["label"] in ("person", "organization_name")}
    places = {e["text"].lower() for e in evidence.get("entities", []) if e["label"] in ("city", "country")
              and e["start"] not in names_at}  # not the same span tagged twice (`GOMBERT` person and city)
    for a in actors:
        at = first.get(a["id"])
        name = a["name"]
        if a["type"] == "person":
            words = [w for w in re.split(r"[\s,]+", name) if w]
            if any(w[0].islower() and w.lower().strip(".") not in PARTICLES for w in words):
                flag("name with lowercase word", name, at)
            if len(words) == 1 and name.lower() in places:
                flag("name is a place", name, at)
        cited_notary = any(re.match(r"(?i)(?:ancien\s+)?nota(?:ire|ris)\b", o) for o in a.get("occupation") or [])
        if a.get("roles") == ["mentioned"] and not a.get("positions_in") and not cited_notary:  # the notary of a cited act
            flag("actor without role", name, at)
        minor = any(r["relation"] == "child" and r["of"] in a.get("represented_by", [])
                    for r in a.get("relatives", []))  # a minor acting through the guardian: no city, no occupation
        if "party" in a.get("roles", []) and a["type"] == "person" and not minor:
            if not (a.get("domicile") or a.get("residence")):
                flag("party without city", name, at)
            if not a.get("occupation") and not a.get("position"):
                flag("party without occupation", name, at)
        if a.get("possible_persons"):
            flag("unresolved identity", f"{name}: {[p['name'] for p in a['possible_persons']]}", at)
    persons = [a for a in actors if a["type"] == "person"]
    city = lambda x: x.get("domicile") or x.get("residence") or x.get("seat")
    for i, a in enumerate(persons):  # left apart although the names are compatible
        for b in persons[i + 1:]:
            ra = {"_name": parse_name(a["name"]), "gender": a.get("gender"), "name": {"text": a["name"]}}
            rb = {"_name": parse_name(b["name"]), "gender": b.get("gender"), "name": {"text": b["name"]}}
            if ra["_name"]["surname"] and compatible(ra, rb) and not (city(a) and city(b) and city(a) != city(b)) \
                    and not a.get("possible_persons") and not b.get("possible_persons"):
                flag("possible duplicate", f"{a['name']} / {b['name']}", first.get(b["id"]))
    review = [e for e in evidence.get("entities", []) if e.get("used_for") == "review"]
    metrics = {"file_id": record["file"]["file_id"], "deed_number": d.get("deed_number"), "event": act,
               "deed_date": (d.get("date") or {}).get("iso"), "actors": len(actors), "parties": len(parties),
               "list_items": items, "review_entities": len(review), "warnings": len(record.get("warnings", []))}
    metrics.update({f"flag: {k}": v for k, v in Counter(f["kind"] for f in flags).items()})
    return metrics, flags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quality check of structured deeds.")
    parser.add_argument("inputs", type=Path, nargs="+", help="The OCR JSON files / folders of the batch")
    parser.add_argument("--out", type=Path, required=True, help="The output folder of cli ocr")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows, report = [], []
    for deed in deed_input.deeds(args.inputs):
        folder = args.out / deed.id
        record = json.loads((folder / f"{deed.id}.ner.json").read_text(encoding="utf-8"))
        evidence = json.loads((folder / f"{deed.id}.entities.json").read_text(encoding="utf-8"))
        metrics, flags = check(deed, record, evidence)
        rows.append(metrics)
        report.append(f"## {deed.id} (deed {metrics['deed_number']}, {metrics['event']})\n")
        report += [f"- **{f['kind']}**: {f['detail']}" + (f"  \n  `…{f['context']}…`" if f["context"] else "")
                   for f in flags]
        report.append("")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "qa.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)
    (args.out / "qa_flags.md").write_text("\n".join(report), encoding="utf-8")
    totals = Counter()
    for r in rows:
        totals.update({k[6:]: v for k, v in r.items() if k.startswith("flag: ")})
    print(f"{len(rows)} deeds; flags: {dict(totals.most_common())} -> {args.out / 'qa.csv'}, {args.out / 'qa_flags.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
