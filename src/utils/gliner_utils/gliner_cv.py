""" Cross-validation of the LoRA adapters of one domain (person, location, organisation, legal, date, securities):
    learning curve, augmentation and silver labels.
    Needs the GPU; every step is skipped when its output exists, so a killed run is resumed by starting it again.

    uv run python -m src.utils.gliner_utils.gliner_cv --domain person --folds 3 [--folds-to-run 0 1 2] [--dry-run]
    Detached block per fold (log in output/logs/): setsid nohup src/utils/gliner_utils/run_cv_block.sh <domain> <fold> &

    Per fold i (output/cv_<domain>/fold<i>/, data in datasets/gliner/cv_<domain>/fold<i>/); the dev/test split is the
    person one for every domain (--split-types person), so all domains share the same dev and test texts:
      gold       gliner_trainset --folds K --fold i: fold i of the dev tasks is scored, never trained on
      frac<f>    the same with only a share f of the training tasks (learning curve)
      aug        gold + entity-substitution variants (gliner_augment)
      silver     gold + the unannotated paragraphs on which this fold's GLiNER2 and GLiNER2.5 gold adapters agree
                 (gliner_silver; adapters of this fold, so the held-out fold never leaks in through the labels)
      both       silver + augmentation
    Trained: GLiNER2 on every data set, GLiNER2.5 on gold (also needed for the silver labels). Every adapter, and both
    models zero-shot, is scored with gliner_compare on the held-out fold (project-45 tasks), with --strip-titles
    --post-rules; the counts of all folds are summed into output/cv_<domain>/summary.md (micro F1 per type, and the
    spread over the folds).
"""

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from src.utils.gliner_utils.gliner_eval import prf

from src.utils.gliner_utils.paths import DESCRIPTIONS, GOLD_CLEAN, GOLD_RAW, UNLABELLED

DESC = lambda name: str(DESCRIPTIONS / f"{name}.json")
# per domain: the types learned and scored, the descriptions, and the names per model (the best zero-shot choices)
DOMAINS = {
    # batch: per step (effective batch 16 through gradient accumulation); fractions: the learning curve
    "person": {"types": ["person", "honorific_title", "occupation", "corporate_position"], "desc": "person",
               "names": {"v2": "snake", "v25": "french"}, "batch": 2, "fractions": [0.25, 0.5, 0.75]},
    "location": {"types": ["country", "city", "street_address"], "desc": "location",
                 "names": {"v2": "spaced", "v25": "spaced"}, "batch": 8, "fractions": []},
    "organisation": {"types": ["organization_name", "corporate_body", "legal_structure", "office_type"],
                     "desc": "organisation", "names": {"v2": "snake", "v25": "french"}, "batch": 8,
                     "fractions": [0.25, 0.5]},
    "legal": {"types": ["legal_act", "deed_number", "archive_reference"], "desc": "legal",
              "names": {"v2": "spaced", "v25": "french"}, "batch": 8, "fractions": [0.25, 0.5]},
    "date": {"types": ["date", "time_period"], "desc": "date", "names": {"v2": "snake", "v25": "french"},
             "batch": 8, "fractions": [0.25, 0.5]},
    # securities is learned as 4 tags (finer types derived by rule, see conventions.derive_securities)
    "securities": {"types": ["quantity", "security", "amount", "capital_category"], "desc": "securities",
                   "names": {"v2": "snake", "v25": "french"}, "batch": 8, "fractions": [0.25, 0.5]},
}
BASES = {"v2": "fastino/gliner2-multi-v1", "v25": "fastino/gliner2.5-multi-v1"}
# model selection (from 2026-12-02, after the organisation CV): 20% of the training tasks for validation (12 instead
# of 6 texts), the best epoch by validation F1 instead of loss (noisy on few mentions, and not following extraction
# quality), and no early stop before epoch 3. The person and location CVs ran with loss, 10% and no minimum.
SELECTION = {"val_fraction": "0.2", "select": "f1", "min_epochs": "3"}


def sh(cmd: list[str], dry: bool) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if not dry:
        subprocess.run([sys.executable, "-m", *cmd], check=True)


def fold_steps(domain: str, i: int, k: int, fractions: list[float], dry: bool) -> None:
    conf = DOMAINS[domain]
    types, desc = conf["types"], conf["desc"]
    data, out = Path(f"datasets/gliner/cv_{domain}/fold{i}"), Path(f"output/cv_{domain}/fold{i}")
    adapters = Path(f"model/gliner/adapters/cv_{domain}/fold{i}")
    sources = ["--source", str(GOLD_CLEAN["project45"]), str(GOLD_RAW["project45"]), "person",
               "--source", str(GOLD_CLEAN["project120"]), str(GOLD_RAW["project120"]), "all", "--types", *types, "--folds", str(k), "--fold", str(i),
               "--val-fraction", SELECTION["val_fraction"]]

    def trainset(name: str, *extra: str) -> Path:
        if not (data / name / "train.json").exists():
            sh(["src.utils.gliner_utils.gliner_trainset", *sources, *extra, "--out", str(data / name)], dry)
        return data / name

    def augment(src: Path, name: str) -> Path:
        if not (data / name / "train.json").exists():
            sh(["src.utils.gliner_utils.gliner_augment", str(src / "train.json"), "--out", str(data / name / "train.json")], dry)
            if not dry:
                for f in ("val.json", "manifest.json"):
                    shutil.copy(src / f, data / name / f)
        return data / name

    def train(model: str, name: str, folder: Path) -> Path:
        target = adapters / f"{model}_{name}"
        if not (target / "final").exists():  # final is written only when training ended (best is saved early)
            sh(["src.utils.gliner_utils.gliner_train", "--model", BASES[model], "--types", *types, "--single",
                "--data-dir", str(folder), "--val-file", str(folder / "val.json"), "--batch-size", str(conf["batch"]),
                "--desc", desc, "--desc-file", DESC(desc), "--names", conf["names"][model],
                "--select", SELECTION["select"], "--min-epochs", SELECTION["min_epochs"], "--out", str(target)], dry)
        return target

    gold = trainset("gold")
    runs = {"v2_gold": train("v2", "gold", gold), "v25_gold": train("v25", "gold", gold)}
    for f in fractions:
        runs[f"v2_frac{f}"] = train("v2", f"frac{f}", trainset(f"frac{f}", "--fraction", str(f)))
    runs["v2_aug"] = train("v2", "aug", augment(gold, "aug"))
    silver_file = data / "silver_labels.json"
    if not silver_file.exists():
        sh(["src.utils.gliner_utils.gliner_silver", str(UNLABELLED), "--adapter", f"v2s{i}={runs['v2_gold']}",
            "--adapter", f"v25s{i}={runs['v25_gold']}", "--desc-file", DESC(desc),
            "--types", *types, "--out", str(silver_file), "--cache", str(out / "silver_cache")], dry)
    silver = trainset("silver", "--add", str(silver_file))
    runs["v2_silver"] = train("v2", "silver", silver)
    runs["v2_both"] = train("v2", "both", augment(silver, "both"))

    if not (out / "heldout_counts.json").exists():
        cmd = ["src.utils.gliner_utils.gliner_compare", "--export", str(GOLD_CLEAN["project45"]), "--split-export",
               str(GOLD_RAW["project45"]), "--split-types", "person", "--types", *types, "--strip-titles", "--post-rules",
               "--extra-schema", DESC(desc), "--out", str(out), "--cache-from", f"output/cv_{domain}",
               *(x for m in BASES for x in ("--config", f"{m}_zeroshot={m}|{desc}|{conf['names'][m]}|single"))]
        for name, path in runs.items():  # adapter keys per fold: the folds share one prediction cache
            model = "v25" if name.startswith("v25") else "v2"
            cmd += ["--adapter", f"f{i}_{name}={path}",
                    "--config", f"{name}=f{i}_{name}|{desc}|{conf['names'][model]}|scope"]
        sh(cmd, dry)


def summary(domain: str, k: int) -> str:
    totals: dict[str, dict[str, Counter]] = {}
    per_fold: dict[str, list[float]] = {}
    for i in range(k):
        path = Path(f"output/cv_{domain}/fold{i}/heldout_counts.json")
        if not path.exists():
            continue
        for name, counts in json.loads(path.read_text(encoding="utf-8"))["counts"].items():
            for label, c in counts.items():
                totals.setdefault(name, {}).setdefault(label, Counter()).update(c)
            per_fold.setdefault(name, []).append(prf(Counter(counts["ALL"]))[2])
    if not totals:
        return "no fold scored yet"
    labels = ["ALL", *DOMAINS[domain]["types"]]
    lines = ["| config | " + " | ".join(labels) + " | folds (ALL F1) |", "|---|" + "---|" * (len(labels) + 1)]
    for name, counts in totals.items():
        lines.append(f"| {name} | " + " | ".join(f"{prf(counts.get(l, Counter()))[2]:.3f}" for l in labels)
                     + " | " + ", ".join(f"{f:.3f}" for f in per_fold[name]) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-validation of the person adapters (GPU).")
    parser.add_argument("--domain", choices=list(DOMAINS), default="person")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--folds-to-run", type=int, nargs="*", default=None)
    parser.add_argument("--fractions", type=float, nargs="*", default=None,
                        help="Learning-curve shares (default: per domain, none for location)")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands only")
    parser.add_argument("--summary", action="store_true", help="Only write the summary of the scored folds")
    args = parser.parse_args(argv)
    if not args.summary:
        for i in args.folds_to_run if args.folds_to_run is not None else range(args.folds):
            fold_steps(args.domain, i, args.folds,
                       DOMAINS[args.domain]["fractions"] if args.fractions is None else args.fractions, args.dry_run)
    table = summary(args.domain, args.folds)
    Path(f"output/cv_{args.domain}").mkdir(parents=True, exist_ok=True)
    Path(f"output/cv_{args.domain}/summary.md").write_text(
        f"# {args.domain} adapters, {args.folds}-fold cross-validation over the dev data (held-out fold, project-45 "
        "tasks)\n\n"
        "Micro F1 over all folds, with --strip-titles --post-rules. frac<f>: share of the training tasks.\n\n"
        + table + "\n", encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
