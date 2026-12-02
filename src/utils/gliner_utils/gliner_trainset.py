""" Builds GLiNER LoRA training data from the dev halves of Label Studio exports, never from their test halves.

    uv run python -m src.utils.gliner_utils.gliner_trainset \\
        --source data/ner/gold/clean/project45.json data/ner/gold/raw/project45_2026-11-30.json scope \\
        --source data/ner/gold/clean/project120.json data/ner/gold/raw/project120_2026-11-30.json all \\
        --domains person --out datasets/gliner/person

    Every --source is (export, split export, split types): the gold comes from the (cleaned) export, the dev/test split
    from the split export (the original), made exactly as in gliner_schema_eval (same loader, same seed, by task id):
    `scope` splits on the learned types (as a --types run, project-45's person benchmark), `all` on all types (as the
    all-types search, project-120's split, whose dev texts the fix_fr examples came from). Only dev
    tasks are used; 10% of them (whole tasks) are held out as val.json, for early stopping and for choosing the
    adapter's threshold. Long texts are cut into chunks of at most --max-words words, at a line or sentence end that
    is not inside an entity; an entity goes with the chunk holding its span. Every chunk lists all entity types, an
    empty list is a negative.

    With --folds K --fold i the dev tasks of fold i are left out of training (eval_tasks in the manifest, scored by
    gliner_compare); --fraction keeps a share of the training tasks (learning curve); --add appends extra training
    samples (silver labels, augmentation).

    Writes train.json and val.json ({text, entities: {type: [mentions]}}, the format of gliner_train) and
    manifest.json (sources, task ids per part, counts).
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from src.processors.text_processor.entity_extractor import SCHEMA_PATH
from src.utils.gliner_utils.blocks import load_domains, load_labels
from src.utils.gliner_utils.gliner_schema_eval import align, load_gold, split, split_scope

CUT = re.compile(r"\n+\s*|(?<=[.;:!?])\s+")


def chunks(text: str, spans: list[tuple], max_words: int) -> list[tuple[int, int]]:
    """ (start, end) of the chunks of a text: at most max_words words, cut at a line or sentence end (else a space)
        that is not inside a span. """
    inside = lambda pos: any(s < pos < e for _, s, e, _ in spans)
    words = [m.start() for m in re.finditer(r"\S+", text)]
    cuts = [m.end() for m in CUT.finditer(text) if not inside(m.end())]
    spaces = [m.end() for m in re.finditer(r"\s+", text) if not inside(m.end())]
    out, start = [], 0
    while start < len(text):
        rest = [w for w in words if w >= start]
        if len(rest) <= max_words:
            out.append((start, len(text)))
            break
        limit = rest[max_words]  # start of the first word that no longer fits
        end = max((c for c in cuts if start < c <= limit), default=None) \
            or max((c for c in spaces if start < c <= limit), default=None) or limit
        out.append((start, end))
        start = end
    return out


def chunk_sample(sample: dict, labels: list[str], max_words: int) -> list[dict]:
    text = sample["text"]
    out = []
    for start, end in chunks(text, sample["spans"], max_words):
        piece = text[start:end]
        if not piece.strip():
            continue
        entities = {label: [] for label in labels}
        for label, s, e, _ in sample["spans"]:
            mention = text[s:e].strip().rstrip(",;:").strip()  # not the period: `M.`, initials
            if start <= s and e <= end and mention and mention not in entities[label]:
                entities[label].append(mention)
        out.append({"text": piece.strip(), "entities": entities})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GLiNER training data from the dev halves of Label Studio exports.")
    parser.add_argument("--source", nargs=3, action="append", required=True,
                        metavar=("EXPORT", "SPLIT_EXPORT", "SPLIT_TYPES"),
                        help="SPLIT_TYPES: scope (the learned types), all, or domain names (person)")
    parser.add_argument("--domains", nargs="+", default=None, help="Domains of the schema whose types are learned")
    parser.add_argument("--types", nargs="+", default=None, help="Entity types learned (instead of --domains)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--max-words", type=int, default=300)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=0, help="Cross-validation: number of folds over the dev tasks")
    parser.add_argument("--fold", type=int, default=0, help="The fold left out (scored, not trained on)")
    parser.add_argument("--fraction", type=float, default=1.0, help="Learning curve: share of the training tasks")
    parser.add_argument("--sample-seed", type=int, default=0, help="Seed of the --fraction sample")
    parser.add_argument("--add", type=Path, nargs="*", default=[],
                        help="Extra training files ({text, entities[, task]}), e.g. silver labels or augmentation; "
                             "samples of a task held out in this fold are skipped")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    schema_labels = list(load_labels(args.schema))
    domains = load_domains(args.schema)
    labels = args.types or [l for d in (args.domains or domains) for l in domains[d]]
    scope = set(labels)
    parts = {"train": [], "val": []}
    manifest = {"types": labels, "max_words": args.max_words, "seed": args.seed, "sources": []}
    for export, split_export, split_types in args.source:
        plain, _ = load_gold(Path(split_export), set(schema_labels), split_scope(split_types, scope, args.schema))
        dev_plain, test_plain = split(plain, args.seed)
        dev = align(dev_plain, load_gold(Path(export), set(schema_labels), scope, clean=True)[0])
        test_ids, test_texts = {s["task"] for s in test_plain}, {s["text"] for s in test_plain}
        assert not test_ids & {s["task"] for s in dev} and not test_texts & {s["text"] for s in dev}, "test in dev"
        order = list(range(len(dev)))
        random.Random(args.seed).shuffle(order)
        eval_ids: set = set()
        if args.folds:  # cross-validation: fold `--fold` of the dev tasks is scored, never trained on
            eval_ids = {dev[i]["task"] for i in order[args.fold::args.folds]}
            order = [i for i in order if dev[i]["task"] not in eval_ids]
        n_val = max(1, round(len(order) * args.val_fraction))
        val_ids = {dev[i]["task"] for i in order[:n_val]}
        train_order = order[n_val:]
        if args.fraction < 1:  # learning curve: a seeded share of the training tasks
            train_order = random.Random(args.seed + 1000 + args.sample_seed).sample(
                train_order, max(1, round(len(train_order) * args.fraction)))
        train_ids = {dev[i]["task"] for i in train_order}
        for s in dev:
            part = "val" if s["task"] in val_ids else "train" if s["task"] in train_ids else None
            if part:
                parts[part] += chunk_sample(s, labels, args.max_words)
        manifest["sources"].append({
            "export": export, "split_export": split_export, "split_types": split_types, "test_tasks": sorted(test_ids),
            "eval_tasks": sorted(eval_ids), "val_tasks": sorted(val_ids), "train_tasks": sorted(train_ids)})
        print(f"{Path(export).name}: dev {len(dev)} tasks: {len(train_ids)} train, {len(val_ids)} val, "
              f"{len(eval_ids)} eval (fold); test {len(test_ids)} tasks left out")
    for path in args.add:  # extra training samples (silver labels, augmentation), train only
        added = json.loads(path.read_text(encoding="utf-8"))
        parts["train"] += [s for s in added if not args.folds or s.get("task") not in
                           {t for src in manifest["sources"] for t in src["eval_tasks"] + src["val_tasks"]}]
        manifest.setdefault("added", []).append({"file": str(path), "samples": len(added)})
        print(f"{path}: {len(added)} extra training samples")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, samples in parts.items():
        (args.out / f"{name}.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
        counts = Counter(l for s in samples for l, v in s["entities"].items() for _ in v)
        empty = sum(not any(s["entities"].values()) for s in samples)
        lengths = sorted(len(s["text"].split()) for s in samples)
        missing = sum(m not in s["text"] for s in samples for v in s["entities"].values() for m in v)
        manifest[name] = {"chunks": len(samples), "empty_chunks": empty, "entities": dict(counts)}
        print(f"{name}: {len(samples)} chunks ({empty} without entities), words median {lengths[len(lengths) // 2]} "
              f"max {lengths[-1]}, entities {dict(counts)}, not found in their chunk: {missing}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Wrote train.json, val.json and manifest.json to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
