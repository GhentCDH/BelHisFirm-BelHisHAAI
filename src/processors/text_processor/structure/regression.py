""" Regression harness for the structuring rules: re-links the company deeds (with their stored entities) and the
    Label Studio gold tasks, computes key metrics and compares them with a stored baseline, so that a rule change is
    kept only if it fixes its error class without side effects elsewhere.

    uv run python -m src.processors.text_processor.structure.regression --baseline     # store the current metrics
    uv run python -m src.processors.text_processor.structure.regression                # compare with the baseline

    Metrics per company deed: act type, date, form, notary, registration, deposit, company name, number of actors and
    parties, role counts, actors without role, meetings, securities, object, term, seat host, contributions, QA flag
    counts. Over the gold tasks: actors, role
    counts, occupations, positions, relatives, meetings, securities.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from src.utils.gliner_utils.paths import GOLD_CLEAN, TEST_DEEDS

DEEDS = TEST_DEEDS
GOLD = GOLD_CLEAN["project45"]
OUT = Path("output/structured/company_deeds")
GOLD_OUT = Path("output/structured/regression_gold")
BASELINE = Path("output/structured/regression_baseline.json")


def run(args: list[str]) -> None:
    subprocess.run([sys.executable, "-m", *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def metrics() -> dict:
    run(["src.processors.text_processor.structure.cli", "ocr", str(DEEDS), "--out", str(OUT), "--reuse-entities",
         "--labelstudio"])
    run(["src.processors.text_processor.structure.qa", str(DEEDS), "--out", str(OUT)])
    run(["src.processors.text_processor.structure.cli", "gold", str(GOLD), "--out", str(GOLD_OUT)])
    out = {"deeds": {}, "gold": {}}
    qa = {}
    import csv
    for row in csv.DictReader(open(OUT / "qa.csv", encoding="utf-8")):
        qa[row["file_id"]] = {k[6:]: int(v) for k, v in row.items() if k.startswith("flag: ") and v}
    for f in sorted(OUT.glob("*/*.ner.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        d, c, actors = r.get("deed", {}), r.get("company", {}), r.get("actors", [])
        roles = Counter(x for a in actors for x in a.get("roles", []))
        roles.update(c.get("roles", []))
        positions = Counter(f"{x['position']} ({x.get('change')})" for a in actors for x in a.get("positions_in", []))
        out["deeds"][r["file"]["file_id"]] = {
            "act": (d.get("act") or {}).get("type"), "secondary": (d.get("act") or {}).get("secondary"),
            "date": (d.get("date") or {}).get("iso"), "form": d.get("form"), "notary": (d.get("notary") or {}).get("name"),
            "registration": (d.get("registration") or {}).get("reference"), "deposit": (d.get("deposit") or {}).get("court"),
            "meetings": len(d.get("meetings", [])) + (1 if d.get("meeting") else 0), "company": c.get("name"),
            "securities": len(c.get("shares", [])), "actors": len(actors), "roles": dict(sorted(roles.items())),
            "positions": dict(sorted(positions.items())),
            "object": bool(c.get("object")), "term": {k: (v.get("iso") if isinstance(v, dict) else v)
                                                      for k, v in (c.get("term") or {}).items()},
            "seat_at": ((c.get("seat") or {}).get("at") or {}).get("name"),
            "contributions": sum(len(a.get("contribution", [])) for a in actors),
            "clauses": {k: c[k] if isinstance(c.get(k), (dict, str)) else len(c.get(k) or [])
                        for k in ("financial_year_end", "general_meeting", "profit_distribution", "voting_rights")},
            "acts": {"company": len(c.get("acts", [])), "firms": sum(len(a.get("acts", [])) for a in actors),
                     "deed": len(r.get("cited_acts", []))},
            "qa": qa.get(r["file"]["file_id"], {})}
    roles, totals, positions = Counter(), Counter(), Counter()
    for f in GOLD_OUT.glob("*/*.ner.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        totals["tasks"] += 1
        d = r.get("deed", {})
        totals["meetings"] += len(d.get("meetings", [])) + (1 if d.get("meeting") else 0)
        totals["securities"] += len((r.get("company") or {}).get("shares", []))
        totals["acts"] += bool((d.get("act") or {}).get("type"))
        c = r.get("company") or {}
        totals["object"] += bool(c.get("object"))
        totals["term"] += bool(c.get("term"))
        totals["seat_address"] += bool((c.get("seat") or {}).get("street_address"))
        totals["contributions"] += sum(len(a.get("contribution", [])) for a in r.get("actors", []))
        for k in ("financial_year_end", "general_meeting", "profit_distribution", "voting_rights"):
            totals[k] += bool(c.get(k))
        totals["company_acts"] += len(c.get("acts", []))
        totals["firm_acts"] += sum(len(a.get("acts", [])) for a in r.get("actors", []))
        roles.update((r.get("company") or {}).get("roles", []))
        for a in r.get("actors", []):
            totals["actors"] += 1
            roles.update(a.get("roles", []))
            for k in ("occupation", "position", "relatives", "holdings", "distinctions"):
                totals[k] += len(a.get(k, []))
            positions.update(f"{x['position']} ({x.get('change')})" for x in a.get("positions_in", []))
    out["gold"] = {"totals": dict(sorted(totals.items())), "roles": dict(sorted(roles.items())),
                   "positions": dict(sorted(positions.items()))}
    return out


def diff(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new), key=str):
            yield from diff(old.get(k), new.get(k), f"{path}.{k}" if path else str(k))
    elif old != new:
        yield path, old, new


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regression harness of the structuring rules.")
    parser.add_argument("--baseline", action="store_true", help="Store the current metrics as the baseline")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    current = metrics()
    if args.baseline or not BASELINE.exists():
        BASELINE.write_text(json.dumps(current, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"baseline stored: {BASELINE}")
        return 0
    changes = list(diff(json.loads(BASELINE.read_text(encoding="utf-8")), current))
    for path, old, new in changes:
        print(f"{path}: {old} -> {new}")
    print(f"{len(changes)} differences against {BASELINE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
