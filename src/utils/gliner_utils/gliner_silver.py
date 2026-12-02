""" Silver training data: unannotated paragraphs labelled by two LoRA adapters, kept only where they agree with
    high confidence. Needs the GPU (two models are run).

    uv run python -m src.utils.gliner_utils.gliner_silver data/ner/unlabelled/pages_2026-11-30 \\
        --adapter v2_lora=model/gliner/adapters/gliner2-person-gold/person \\
        --adapter v25_lora=model/gliner/adapters/gliner25-person-gold/person \\
        --desc-file src/processors/text_processor/schema_variants/descriptions/person.json \\
        --out datasets/gliner/silver_v1/train.json

    The input folder holds one folder per page with paragraphs.json (the layout label of every paragraph) and the
    paragraph_*.txt files; Text and Section-header paragraphs are used. Both adapters run with the names and descriptions
    of their train_config.json and the person-only pass; the output gets the conventions (titles stripped, the rules of
    conventions.py). A paragraph is kept only when (1) both adapters find the same (type, text) entities at or above
    --high, and (2) neither has an entity between --low and --high: an uncertain entity means the paragraph can't be
    trusted as complete, and a paragraph with a missing entity would teach the model a false negative. Paragraphs with
    no entity at all are kept as negatives up to --negatives of the kept ones.
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

from src.utils.gliner_utils.blocks import load_domains, load_labels
from src.utils.gliner_utils.gliner_eval import norm
from src.utils.gliner_utils.gliner_schema_eval import ADAPTERS, MODELS, SCHEMA_PATH, Post, run_config

LAYOUT = {"Text", "Section-header"}


def paragraphs(folder: Path, min_words: int = 5, max_words: int = 300) -> list[dict]:
    out = []
    for page in sorted(p for p in folder.iterdir() if (p / "paragraphs.json").exists()):
        for item in json.loads((page / "paragraphs.json").read_text(encoding="utf-8"))["paragraphs"]:
            path = page / item.get("file", "")
            if item.get("label") not in LAYOUT or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").strip()
            if min_words <= len(text.split()) <= max_words:
                out.append({"text": text, "source": f"{page.name}/{path.name}"})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Silver training data from two agreeing LoRA adapters.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--adapter", action="append", required=True, help="KEY=DIR of gliner_train, give two")
    parser.add_argument("--desc-file", type=Path, nargs="*", default=[])
    parser.add_argument("--domain", default="person")
    parser.add_argument("--types", nargs="+", default=None, help="Entity types (instead of --domain)")
    parser.add_argument("--high", type=float, default=0.9)
    parser.add_argument("--low", type=float, default=0.3)
    parser.add_argument("--negatives", type=float, default=0.2, help="Empty paragraphs kept, as a share of the kept ones")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("output/gliner_silver"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    labels = args.types or load_domains(SCHEMA_PATH)[args.domain]
    scope = set(labels)
    samples = paragraphs(args.folder)
    post = Post(cache=args.cache, strip_titles=True, rules=True)
    extra = {p.stem: load_labels(p) for p in args.desc_file}
    runners: dict = {}
    found = []
    for item in args.adapter:
        key, _, folder = item.partition("=")
        meta = json.loads((Path(folder) / "train_config.json").read_text(encoding="utf-8"))
        MODELS[key], ADAPTERS[key] = meta["model"], Path(folder)
        cfg = {"model": key, "desc": meta["desc"], "names": meta["names"], "structure": "scope"}
        found.append(run_config(cfg, samples, f"silver_{args.folder.name}", SCHEMA_PATH, post, extra, runners, scope))
    for runner in runners.values():
        runner.close()

    kept, empty, dropped = [], [], 0
    for sample, *predictions in zip(samples, *found):
        sure = [{(e["label"], norm(e["text"])) for e in p if e["confidence"] >= args.high} for p in predictions]
        unsure = any(args.low <= e["confidence"] < args.high for p in predictions for e in p)
        if unsure or any(s != sure[0] for s in sure[1:]):
            dropped += 1
            continue
        entities = {label: [] for label in labels}
        for p in predictions[:1]:
            for e in p:
                if e["confidence"] >= args.high and e["text"] not in entities[e["label"]]:
                    entities[e["label"]].append(e["text"])
        target = kept if any(entities.values()) else empty
        target.append({"text": sample["text"], "entities": entities, "source": sample["source"], "silver": True})
    random.Random(args.seed).shuffle(empty)
    out = kept + empty[:round(len(kept) * args.negatives)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {label: sum(len(s["entities"][label]) for s in out) for label in labels}
    print(f"{len(samples)} paragraphs: {len(kept)} kept with entities, {min(len(empty), round(len(kept) * args.negatives))}"
          f" kept empty, {dropped} dropped (uncertain or the adapters disagree); entities {counts} -> {args.out}")
    for s in random.Random(args.seed).sample(kept, min(30, len(kept))):  # spot check
        print(f"  [{s['source']}] {s['text'][:120]!r} -> " + "; ".join(
            f"{label}: {', '.join(v)}" for label, v in s["entities"].items() if v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
