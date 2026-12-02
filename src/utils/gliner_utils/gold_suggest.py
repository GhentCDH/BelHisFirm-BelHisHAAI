""" Model suggestions for missing gold annotations, for a human to accept or reject in Label Studio.

    uv run python -m src.utils.gliner_utils.gold_suggest --domain person \\
        --export data/ner/gold/clean/project45.json --split-export data/ner/gold/raw/project45_2026-11-30.json

    Uses the cross-validation of gliner_cv: every dev text was predicted by the adapter of the fold that held it out
    (`f<i>_<config>` in output/cv_<domain>/cache), so no suggestion comes from a model trained on that text. A
    suggestion is a prediction at or above --min-confidence, after the post-processing rules, that overlaps no gold
    span and passes the conventions (clean_export.acceptable). Written as Label Studio tasks (the gold as an
    annotation, the suggestions as a prediction; only tasks with suggestions) and a CSV summary.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from src.utils.gliner_utils.clean_export import acceptable
from src.utils.gliner_utils.gliner_cv import DOMAINS
from src.utils.gliner_utils.paths import same_file
from src.utils.gliner_utils.gliner_schema_eval import (SCHEMA_PATH, Post, align, load_gold, load_labels, split,
                                                       split_scope)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Out-of-fold model suggestions for missing gold annotations.")
    parser.add_argument("--domain", choices=list(DOMAINS), required=True)
    parser.add_argument("--export", type=Path, required=True, help="The (cleaned) export to complete")
    parser.add_argument("--split-export", type=Path, required=True)
    parser.add_argument("--config", default="v2_gold", help="CV adapter whose out-of-fold predictions are used")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--out", type=Path, default=Path("output/gold_review"))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    conf = DOMAINS[args.domain]
    types = set(conf["types"])
    labels = set(load_labels(SCHEMA_PATH)) | types
    plain, _ = load_gold(args.split_export, labels, split_scope("person", types))
    dev_plain, _ = split(plain, 42)
    dev = align(dev_plain, load_gold(args.export, labels, types)[0])
    tasks = {t["id"]: t for t in json.loads(args.export.read_text(encoding="utf-8"))}
    post = Post(cache=Path("."), strip_titles=True, rules=True)
    suggestions: dict[int, list[dict]] = {}
    for i in range(args.folds):
        meta = json.loads(Path(f"model/gliner/adapters/cv_{args.domain}/fold{i}/{args.config}/train_config.json")
                          .read_text(encoding="utf-8"))["manifest"]
        source = next(s for s in meta["sources"] if same_file(s["split_export"], args.split_export))
        held = set(source["eval_tasks"])
        needed = sorted(k for k, s in enumerate(dev) if s["task"] in held | set(source["val_tasks"]))
        subset = [dev[k] for k in needed]
        key = hashlib.sha1(",".join(str(s["task"]) for s in subset).encode()).hexdigest()[:10]
        cache = next(Path(f"output/cv_{args.domain}/cache").glob(f"f{i}_{args.config}__*__dev_{key}*"))
        raw = post.apply(json.loads(cache.read_text(encoding="utf-8")), types, [s["text"] for s in subset])
        for sample, predicted in zip(subset, raw):
            if sample["task"] not in held:
                continue
            text, gold = sample["text"], [(a, b) for _, a, b, _ in sample["spans"]]
            found = [e for e in predicted if e["confidence"] >= args.min_confidence
                     and not any(a < e["end"] and e["start"] < b for a, b in gold)
                     and acceptable(e["label"], text, e["start"], e["end"])]
            if found:
                suggestions[sample["task"]] = found

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.export.name.split('.')[0]}_{args.domain}"
    out_tasks, rows = [], []
    for task_id, found in suggestions.items():
        task = tasks[task_id]
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        result = [{"id": f"s{n}", "type": "labels", "from_name": "label", "to_name": "text", "score": e["confidence"],
                   "value": {"start": e["start"], "end": e["end"], "text": e["text"], "labels": [e["label"]]}}
                  for n, e in enumerate(found)]
        out_tasks.append({"id": task_id, "data": task["data"],
                          "annotations": [{"result": done[-1]["result"]}] if done else [],
                          "predictions": [{"model_version": f"suggest-{args.domain}-{args.config}", "result": result}]})
        text = task["data"]["text"]
        rows += [{"task": task_id, "label": e["label"], "text": e["text"], "confidence": round(e["confidence"], 3),
                  "context": text[max(0, e["start"] - 50):e["end"] + 30].replace("\n", " ")} for e in found]
    (args.out / f"{stem}_suggestions.json").write_text(json.dumps(out_tasks, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    with open(args.out / f"{stem}_suggestions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["task", "label", "text", "confidence", "context"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} suggestions in {len(out_tasks)} tasks: {dict(Counter(r['label'] for r in rows))} -> "
          f"{args.out / (stem + '_suggestions.json')} (+ .csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
