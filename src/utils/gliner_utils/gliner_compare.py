""" Scores fixed GLiNER configurations side by side, zero-shot and with LoRA adapters (gliner_train), without a search.

    uv run python -m src.utils.gliner_utils.gliner_compare \\
        --export data/ner/gold/clean/project45.json --split-export data/ner/gold/raw/project45_2026-11-30.json \\
        --types person honorific_title occupation corporate_position --strip-titles \\
        --extra-schema src/processors/text_processor/schema_variants/fix_fr.json \\
        --adapter v2_person=model/gliner/adapters/gliner2-person-gold/person \\
        --config v2=v2|fix_fr|snake|single --config v2_lora=v2_person|fix_fr|snake|domain \\
        --check-export data/ner/gold/clean/project120.json --check-split-export data/ner/gold/raw/project120_2026-11-30.json \\
        --out output/gliner_compare_person [--final]

    The dev/test split is the one of gliner_schema_eval (made on --split-export over --types, by task id). The global
    threshold of a zero-shot config is chosen on the whole dev set; that of an adapter on the dev tasks it did not
    train on (val_tasks of its gliner_trainset manifest). Every config is then reported on those held-out val tasks,
    the only dev texts no config trained on. --final scores every config once on the test set (bootstrap against the
    first config) and on the test half of --check-export (split over all types, as the all-types search did).
    An adapter config must use the desc / names of its train_config.json and the `domain` structure.
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

from src.utils.gliner_utils.blocks import load_labels
from src.utils.gliner_utils.conventions import MERGE
from src.utils.gliner_utils.gliner_eval import bootstrap, score
from src.utils.gliner_utils.paths import same_file
from src.utils.gliner_utils.gliner_schema_eval import (ADAPTERS, MODELS, SCHEMA_PATH, Post, best_global,
                                                       align, global_thresholds, load_gold, per_type_table, predicted, split_scope,
                                                       run_config, split)


def parse_config(text: str) -> tuple[str, dict]:
    name, _, rest = text.partition("=")
    values = rest.split("|")
    if len(values) != 4:
        raise argparse.ArgumentTypeError(f"--config NAME=model|desc|names|structure, not {text!r}")
    return name, dict(zip(("model", "desc", "names", "structure"), values))


def split_gold(export: Path, split_export: Path, schema_labels, split_on, labels, args):
    """ (dev, test) of an export, the split made on split_export over split_on (None: all types), by task id. """
    plain, _ = load_gold(split_export, set(schema_labels), split_on)
    samples, _ = load_gold(export, set(schema_labels), set(labels), args.clean_gold, args.post.merge)
    return tuple(align(part, samples) for part in split(plain, args.seed))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score fixed GLiNER configurations, zero-shot and with adapters.")
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--split-export", type=Path, required=True)
    parser.add_argument("--split-types", default="scope",
                        help="Types the dev/test split is made on: scope (--types), all, or domain names (person)")
    parser.add_argument("--types", nargs="+", required=True)
    parser.add_argument("--config", type=parse_config, action="append", required=True)
    parser.add_argument("--adapter", action="append", default=[], help="KEY=DIR of gliner_train (with train_config.json)")
    parser.add_argument("--extra-schema", type=Path, nargs="*", default=[])
    parser.add_argument("--clean-gold", action="store_true")
    parser.add_argument("--strip-titles", action="store_true")
    parser.add_argument("--merge-occupation", action="store_true")
    parser.add_argument("--post-rules", action="store_true",
                        help="Roles lose determiners, get their qualifier and lexicon type; combined titles split")
    parser.add_argument("--lexicon-recall", action="store_true",
                        help="Add the lexicon words no prediction covers (part of the gold was added by this rule)")
    parser.add_argument("--check-export", type=Path, default=None)
    parser.add_argument("--check-split-export", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-from", type=Path, default=None)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--final", action="store_true", help="Also score every config once on the test sets")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.post = Post(cache=args.cache_from or args.out, strip_titles=args.strip_titles,
                     merge=dict(MERGE) if args.merge_occupation else {}, cache_only=args.cache_only,
                     rules=args.post_rules, lexicon_recall=args.lexicon_recall)

    trained: dict[str, dict] = {}
    for item in args.adapter:
        key, _, folder = item.partition("=")
        meta = json.loads((Path(folder) / "train_config.json").read_text(encoding="utf-8"))
        base = next((k for k, v in MODELS.items() if v == meta["model"]), None)
        MODELS[key], ADAPTERS[key], trained[key] = meta["model"], Path(folder), meta
        print(f"Adapter {key}: {folder} on {base or meta['model']}, desc {meta['desc']}, names {meta['names']}")
    configs = dict(args.config)
    for name, cfg in configs.items():
        if cfg["model"] in trained:
            meta = trained[cfg["model"]]
            if (cfg["desc"], cfg["names"]) != (meta["desc"], meta["names"]) or cfg["structure"] not in ("domain", "scope"):
                parser.error(f"{name}: an adapter config must be {cfg['model']}|{meta['desc']}|{meta['names']}|scope")
        elif cfg["model"] not in MODELS:
            parser.error(f"{name}: unknown model {cfg['model']}")

    schema_labels = list(load_labels(SCHEMA_PATH))
    scope = set(args.types)
    labels = [l for l in schema_labels if l in scope and l not in args.post.merge]
    extra = {p.stem: load_labels(p) for p in args.extra_schema}
    dev, test = split_gold(args.export, args.split_export, schema_labels, split_scope(args.split_types, scope),
                           labels, args)
    val_ids, eval_ids = set(), set()
    for meta in trained.values():
        for source in (meta.get("manifest") or {}).get("sources", []):
            if same_file(source["split_export"], args.split_export):
                val_ids |= set(source["val_tasks"])
                eval_ids |= set(source.get("eval_tasks", []))
    val_idx = [i for i, s in enumerate(dev) if s["task"] in val_ids] or list(range(len(dev)))
    # a cross-validation fold (eval_tasks) is reported; else the held-out val tasks
    report_idx = [i for i, s in enumerate(dev) if s["task"] in eval_ids] or val_idx
    print(f"dev {len(dev)}, test {len(test)}; reported on {len(report_idx)} held-out dev tasks"
          + (" (cross-validation fold)" if eval_ids else "" if val_ids else " (no adapter: the whole dev set)"))
    args.out.mkdir(parents=True, exist_ok=True)
    runners: dict = {}

    def run(cfg, samples, split_name):
        return run_config(cfg, samples, split_name, SCHEMA_PATH, args.post, extra, runners, scope)

    thresholds, val_runs, counts = {}, {}, {}
    val = [dev[i] for i in report_idx]
    # In a cross-validation run only the held-out fold and the val tasks are needed: every config (zero-shot too) is
    # run on those only and tuned on the val tasks. The cache name carries the subset, so subsets never mix.
    needed = sorted(set(report_idx) | set(val_idx)) if eval_ids else list(range(len(dev)))
    subset = [dev[i] for i in needed]
    split_name = "dev" if not eval_ids else "dev_" + hashlib.sha1(
        ",".join(str(s["task"]) for s in subset).encode()).hexdigest()[:10]
    print(f"configs run on {len(subset)} of {len(dev)} dev texts")
    for name, cfg in configs.items():
        found = run(cfg, subset, split_name)
        raw = [None] * len(dev)
        for i, r in zip(needed, found):
            raw[i] = r
        tune = val_idx if cfg["model"] in trained or eval_ids else range(len(dev))
        t, _ = best_global([dev[i] for i in tune], [raw[i] for i in tune], labels)
        thresholds[name] = t
        val_runs[f"{name} (t {t:.1f})"] = ([raw[i] for i in report_idx], global_thresholds(labels, t))
        counts[name] = {label: dict(c) for label, c in
                        score(val, predicted(*val_runs[f"{name} (t {t:.1f})"]), set(labels))[0].items()}
    (args.out / "heldout_counts.json").write_text(json.dumps({"thresholds": thresholds, "counts": counts}, indent=1),
                                                  encoding="utf-8")
    table = per_type_table(val, val_runs, labels)
    print(f"\nHeld-out dev tasks ({len(val)})\n{table}")
    report = [f"# Configurations compared\n", *(f"- {n}: `{c}`" for n, c in configs.items()),
              f"\n## Held-out dev tasks ({len(val)})\n", table]

    if args.final:
        sets = [("test", args.export.stem, test, "test")]
        if args.check_export:
            _, check_test = split_gold(args.check_export, args.check_split_export or args.check_export,
                                       schema_labels, None, labels, args)
            sets.append(("check", args.check_export.stem, check_test, f"checktest_{args.check_export.stem}"))
        for kind, stem, samples, split_name in sets:
            runs, per_sample = {}, {}
            for name, cfg in configs.items():
                raw = run(cfg, samples, split_name)
                key = f"{name} (t {thresholds[name]:.1f})"
                runs[key] = (raw, global_thresholds(labels, thresholds[name]))
                per_sample[name] = score(samples, predicted(*runs[key]), set(labels))[1]
            table = per_type_table(samples, runs, labels)
            print(f"\n{kind}: {stem} ({len(samples)} samples)\n{table}")
            bootstrap(per_sample, next(iter(configs)))
            report += [f"\n## {kind}: {stem} ({len(samples)} samples)\n", table]
    for runner in runners.values():
        runner.close()
    (args.out / "compare.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {args.out / 'compare.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
