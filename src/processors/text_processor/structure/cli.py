""" Structured records from deeds: OCR JSON per deed -> GLiNER (or gold entities) -> linker -> per deed
    <out>/<record_id>/<record_id>.ner.json (the database record: values only) + <record_id>.actors.csv (one row per actor) +
    <record_id>.entities.json (all evidence: every entity with offsets, confidence, page element / bbox and where it
    went in the record, the passages of the fields read by pattern, the sections).

    uv run python -m src.processors.text_processor.structure.cli ocr <OCR JSON files or folders holding them> \\
        --out output/structured/company_deeds [--config domains.json] [--reuse-entities] [--labelstudio]
    uv run python -m src.processors.text_processor.structure.cli gold data/ner/gold/clean/project45.json \\
        --out output/structured/gold_project45 [--labelstudio] [--limit 50]

    `ocr` runs the domains' models (GPU); `gold` uses the latest annotation of a Label Studio export as the entities
    (no model: measures the linker alone). --labelstudio also writes labelstudio_tasks.json with the links as
    relations, to correct by hand (the evaluation set).
"""

import argparse
import json
import sys
from pathlib import Path

from src.processors.text_processor.structure import export, input as deed_input, linker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deeds to company and party records.")
    sub = parser.add_subparsers(dest="mode", required=True)
    ocr = sub.add_parser("ocr", help="OCR JSON per deed, NER with the domains' models")
    ocr.add_argument("inputs", type=Path, nargs="+", help="<record_id>_OCR.json files, or folders holding them")
    ocr.add_argument("--config", type=Path, default=None)
    ocr.add_argument("--reuse-entities", action="store_true",
                     help="Use <out>/<id>/<id>.entities.json of an earlier run instead of running the models")
    ocr.add_argument("--corrections", type=Path, default=None,
                     help="CSV year,printed_number,number: deed numbers misprinted in the Moniteur and corrected in its "
                          "table of contents (`renseigné par erreur sous le no 343`)")
    ocr.add_argument("--schema", type=Path, default=Path("src/processors/text_processor/IEschema.json"),
                     help="Schema with the learned types (the staged one holds the 4 securities tags)")
    gold = sub.add_parser("gold", help="Label Studio export, its annotations as the entities")
    gold.add_argument("export", type=Path)
    gold.add_argument("--limit", type=int, default=None)
    for p in (ocr, gold):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--labelstudio", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    records, tasks = [], []
    if args.mode == "ocr":
        from src.processors.text_processor.structure import ner

        deeds = deed_input.deeds(args.inputs)
        if args.corrections:
            deed_input.apply_corrections(deeds, args.corrections)
        cache = lambda d: args.out / d.id / f"{d.id}.entities.json"
        todo = [d for d in deeds if not (args.reuse_entities and cache(d).exists())]
        if todo:  # iterate on the linker without running the models again: --reuse-entities
            config = ner.load_config(args.config) if args.config else ner.load_config()
            found = ner.run([d.text for d in todo], config, args.schema if args.schema.exists() else ner.SCHEMA_PATH)
            for deed, ents in zip(todo, found):
                cache(deed).parent.mkdir(parents=True, exist_ok=True)
                cache(deed).write_text(json.dumps(ents, ensure_ascii=False), encoding="utf-8")
        for deed in deeds:
            stored = json.loads(cache(deed).read_text(encoding="utf-8"))
            ents = stored["entities"] if isinstance(stored, dict) else stored
            ents = [e for e in ents if not e.get("rule")]  # the linker makes the rule entities again
            ents = [x for e in ents for x in linker.model_span(e)]  # and widens the occupations again
            for e in ents:  # the text as in the deed text now (it may have been repaired since: `GomBERT` -> `Gombert`)
                e["text"] = deed.text[e["start"]:e["end"]]
            linked = linker.link(deed.text, ents, deed.header)
            record, evidence = export.build(deed, linked, linked["entities"], cache(deed).name)
            records.append(record)
            # <id>.entities.json: all evidence — every entity with offsets, confidence, element and where it went
            cache(deed).write_text(json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
            if args.labelstudio:
                tasks.append(export.labelstudio_task(deed.text, ents, linked, {"file_id": deed.id}))
    else:
        for task in json.loads(args.export.read_text(encoding="utf-8"))[:args.limit]:
            done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
            if not done:
                continue
            text = task["data"]["text"]
            ents = []
            for r in done[-1]["result"]:  # the text from the deed itself (the export writes `\n` as two characters)
                if r.get("type") != "labels":
                    continue
                s, e = r["value"]["start"], min(r["value"]["end"], len(text))
                while e > s and text[e - 1] in " \n\t":
                    e -= 1
                if e > s:
                    ents.append({"label": r["value"]["labels"][0], "text": text[s:e], "start": s, "end": e})
            deed = deed_input.Deed(id=f"task_{task['id']}", text=text,
                                   pieces=[{"start": 0, "end": len(text), "task": task["id"]}])
            linked = linker.link(text, ents)
            records.append(export.deed_json(deed, linked))
            if args.labelstudio:
                tasks.append(export.labelstudio_task(text, ents, linked, {"source_task": task["id"]}))
    export.write(args.out, records)
    if tasks:
        (args.out / "labelstudio_tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    parties = sum(len(r.get("actors", [])) for r in records)
    mentions = sum(len(a.get("variants", [])) for r in records for a in r.get("actors", []))
    print(f"{len(records)} deeds, {parties} persons/firms ({mentions} name variants) -> {args.out}/<id>/<id>.ner.json + .actors.csv"
          + (" and labelstudio_tasks.json" if tasks else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
