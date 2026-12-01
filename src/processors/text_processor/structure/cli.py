""" Structured records from deeds: NER (or gold entities) -> linker -> JSON per deed + persons.csv / companies.csv.

    uv run python -m src.processors.text_processor.structure.cli ocr <deed folders or their parent> [--unit deed] \\
        --out output/structured/20261130_145300 [--config domains.json] [--labelstudio]
    uv run python -m src.processors.text_processor.structure.cli gold experiments/project-45-…clean.json \\
        --out output/structured/gold45 [--labelstudio] [--limit 50]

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
    ocr = sub.add_parser("ocr", help="OCR paragraph folders, NER with the domains' models")
    ocr.add_argument("folders", type=Path, nargs="+")
    ocr.add_argument("--unit", choices=["deed", "page"], default="deed",
                     help="deed: one folder per deed (normal); page: one folder per page, deeds split at act headers")
    ocr.add_argument("--config", type=Path, default=None)
    ocr.add_argument("--reuse-entities", action="store_true", help="Use <out>/entities.json of an earlier run")
    ocr.add_argument("--schema", type=Path, default=Path("src/processors/text_processor/IEschema.next.json"),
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

        deeds = deed_input.deeds(args.folders, args.unit)
        config = ner.load_config(args.config) if args.config else ner.load_config()
        cached = args.out / "entities.json"
        if args.reuse_entities and cached.exists():  # iterate on the linker without running the models again
            entities = json.loads(cached.read_text(encoding="utf-8"))
        else:
            entities = ner.run([d.text for d in deeds], config, args.schema if args.schema.exists() else ner.SCHEMA_PATH)
            args.out.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(entities, ensure_ascii=False), encoding="utf-8")
        for deed, ents in zip(deeds, entities):
            linked = linker.link(deed.text, ents, deed.header)
            records.append(export.deed_json(deed, linked))
            if args.labelstudio:
                tasks.append(export.labelstudio_task(deed.text, ents, linked, {"deed_id": deed.id}))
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
            deed = deed_input.Deed(id=f"task_{task['id']}", text=text, pieces=[(0, len(text), "labelstudio", str(task["id"]), "")])
            linked = linker.link(text, ents)
            records.append(export.deed_json(deed, linked))
            if args.labelstudio:
                tasks.append(export.labelstudio_task(text, ents, linked, {"source_task": task["id"]}))
    export.write(args.out, records)
    if tasks:
        (args.out / "labelstudio_tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    parties = sum(len(r["persons"]) for r in records)
    mentions = sum(len(r["mentions"]) for r in records)
    print(f"{len(records)} deeds, {parties} persons/firms from {mentions} mentions -> {args.out} (persons.csv, companies.csv, <deed>.json"
          + (", labelstudio_tasks.json" if tasks else "") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
