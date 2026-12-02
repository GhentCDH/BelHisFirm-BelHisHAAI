""" Trains LoRA adapters for GLiNER2.5 (boundary architecture) or GLiNER2 (--model fastino/gliner2-multi-v1) on the entity types of IEschema.json: one adapter per
    domain (the "domains" of the schema, the default) or one for all entity types (--single). Used by entities.EntityExtractor
    (and labelstudio_cli --adapter-dir, gliner_eval), a single adapter also by the Joint IE extractor
    (entity_extractor.get_joint(adapter)).

    uv run python -m src.utils.gliner_utils.gliner_train --out model/gliner/adapters/v25_domains
    uv run python -m src.utils.gliner_utils.gliner_train --out model/gliner/adapters/v25_domains --domains date person
    uv run python -m src.utils.gliner_utils.gliner_train --out model/gliner/adapters/v25_single --single
    uv run python -m src.utils.gliner_utils.gliner_train --data-dir model/gliner/data_round2 --out model/gliner/adapters/v25_round2

    The data is train.json of the data folder, made by gliner_convert from the Label Studio export (the older data is
    model/gliner/data, copied from the ghentcdh-glinerv2-tutorial). A domain adapter learns the entity types of its domain
    from the samples that have at least one of them. A part of the samples (--val-split, 10%) is held out as validation
    set: the eval loss is computed every epoch, the best epoch is saved to <out>/[<domain>/]best and training stops early
    when it stops improving, the last epoch is saved to final. With --select f1 the best epoch is the one with the best
    validation F1 instead (entities extracted from the validation texts after every epoch, F1 at the best threshold):
    on a small validation set the loss is noisy and does not follow extraction quality (it can fall while the model
    stops finding entities). --min-epochs keeps early stopping from ending a run before that many epochs. Score the adapters on the untouched test.json with gliner_eval.
"""

import argparse
import gc
import json
import logging
import os
import random
import sys
from pathlib import Path

from src.processors.text_processor.entity_extractor import DEFAULT_MODEL
from src.utils.gliner_utils.blocks import clean_value, load_domains

# Long records fragment the GPU memory, without this a few of them run out of it at batch size 1
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("model/gliner/data")


def clean_entities(text: str, entities: dict[str, list[str]], processor=None) -> tuple[dict[str, list[str]], list[dict]]:
    """ The entities that are really in the text. The boundary architecture refuses a sample with an empty entity,
        one that is not found verbatim (the export has a few with a literal backslash-n) or one that is not made of
        whole words (a partial word such as 'sociétair'), the span architecture silently skips them. Both get the
        same cleaned data. Returns the entities and the dropped ones as {label, value, reason}.

        Args: processor: The model's processor, to also drop what does not align to its word tokens. """
    dropped = []
    kept = {}
    for label, values in entities.items():
        kept[label] = []
        for value in map(clean_value, values):
            if not value:
                dropped.append({"label": label, "value": value, "reason": "empty"})
            elif value not in text:
                dropped.append({"label": label, "value": value, "reason": "not in the text"})
            elif value not in kept[label]:
                kept[label].append(value)
    if processor is not None:
        bad_indexes = {(bad["entity_type"], bad["value_index"]) for bad in processor.find_unalignable_entities(text, kept)}
        for label, index in sorted(bad_indexes, key=lambda item: -item[1]):
            dropped.append({"label": label, "value": kept[label].pop(index), "reason": "not whole words"})
    return kept, dropped


def load_samples(path: Path, processor=None, dropped_out: list | None = None) -> list[dict]:
    """ The {text, entities} samples of a train/test file, without the entities that are not in the text.

        Args: dropped_out: Gets the dropped entities, each as {label, value, reason, text}. """
    samples = json.loads(path.read_text(encoding="utf-8"))
    dropped = []
    for sample in samples:
        sample["entities"], found = clean_entities(sample["text"], sample["entities"], processor)
        dropped += [{**item, "text": sample["text"]} for item in found]
    if dropped:
        logger.info("%s: dropped %d entities that are empty or not in their text", path.name, len(dropped))
    if dropped_out is not None:
        dropped_out.extend(dropped)
    return samples


def show_dropped(dropped: list[dict], context: int = 40) -> None:
    """ Prints the dropped entities with the reason and where they would be in the text. """
    for item in dropped:
        text, value = item["text"], item["value"]
        # Where it nearly is: its first word, else the start of the text
        at = text.find(value.split()[0]) if value.split() and value.split()[0] in text else 0
        snippet = text[max(at - context, 0):at + len(value) + context].replace("\n", "\\n")
        print(f"[{item['label']}] {value!r}  ({item['reason']})\n    ...{snippet}...")
    print(f"\n{len(dropped)} dropped: " + ", ".join(f"{reason} {sum(i['reason'] == reason for i in dropped)}"
                                                    for reason in sorted({i['reason'] for i in dropped})))


def restrict(samples: list[dict], labels: list[str] | None, keep_empty: bool = False) -> list[dict]:
    """ The samples with only these entity types (all of them as keys), without those that have none of them unless
        keep_empty (then they are negatives: the text has none of the types). """
    if labels is None:
        return samples
    reduced = [{"text": s["text"], "entities": {label: s["entities"].get(label, []) for label in labels}} for s in samples]
    return [s for s in reduced if keep_empty or any(s["entities"].values())]


def to_example(sample: dict, specs: dict[str, dict] | None):
    """ A gliner2 InputExample; with specs (gliner_schema_eval.entity_specs) the entity types get the names and
        descriptions the model is given at inference. """
    from gliner2.training.data import InputExample

    if specs is None:
        return InputExample(text=sample["text"], entities=sample["entities"])
    entities = {specs[label]["name"]: values for label, values in sample["entities"].items()}
    descriptions = {specs[label]["name"]: specs[label]["description"] for label in sample["entities"]
                    if specs[label]["description"]}
    return InputExample(text=sample["text"], entities=entities, entity_descriptions=descriptions or None)


def norm(text: str) -> str:
    return " ".join(text.split()).lower()


def make_f1_metric(val_samples: list[dict], specs: dict[str, dict] | None, labels: list[str],
                   thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """ compute_metrics for the gliner2 trainer: micro F1 of the entities extracted from the validation samples, as
        (type, mention) per sample against the gold mentions, at the best of the thresholds (as the threshold is later
        tuned). Returns {"eval_f1", "eval_f1_threshold"}. """
    names = {label: (specs[label]["name"] if specs else label) for label in labels}
    back = {name: label for label, name in names.items()}
    entities = {names[label]: {"description": specs[label]["description"] if specs else None, "threshold": 0.1}
                for label in labels}
    entities = {name: {k: v for k, v in conf.items() if v is not None} for name, conf in entities.items()}
    texts = [s["text"] for s in val_samples]
    gold = [{(label, norm(v)) for label, values in s["entities"].items() if label in names for v in values}
            for s in val_samples]

    def compute(model, _eval_dataset) -> dict:
        import torch

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                base = model.get_base_model() if hasattr(model, "get_base_model") else model
                schema = base.create_schema().entities(entities)
                found = model.batch_extract_long(texts, schema, batch_size=4, threshold=0.1, include_confidence=True,
                                                 include_spans=True)
        finally:
            if was_training:
                model.train()
        predicted = [[(back[name], norm(e["text"]), float(e["confidence"])) for name, items in
                      r.get("entities", {}).items() if name in back for e in items] for r in found]
        best = (0.0, thresholds[0])
        for t in thresholds:
            tp = fp = fn = 0
            for g, p in zip(gold, predicted):
                pred = {(label, text) for label, text, c in p if c >= t}
                tp, fp, fn = tp + len(pred & g), fp + len(pred - g), fn + len(g - pred)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            best = max(best, (f1, t))
        return {"eval_f1": best[0], "eval_f1_threshold": best[1]}

    return compute


def train_adapter(model_name: str, data_file: Path, out_dir: Path, epochs: int, seed: int,
                  batch_size: int, effective_batch: int, val_split: float = 0.1, patience: int = 3,
                  labels: list[str] | None = None, specs: dict[str, dict] | None = None,
                  val_file: Path | None = None, select: str = "loss", min_epochs: int = 1) -> Path:
    """ Trains the LoRA adapter on a fresh copy of the base model. With a validation split the best epoch (lowest eval
        loss) is saved to out_dir/best and returned, else the last epoch, out_dir/final.

        Args: labels: Only these entity types, of the samples that have one, None for all.
              specs: label -> {name, description} the model is given (as at inference), None for the plain labels.
              val_file: Validation samples (e.g. whole held-out tasks of gliner_trainset) instead of val_split;
                        with a val_file the samples without entities are kept as negatives. """
    import torch
    from gliner2 import AutoExtractor
    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig

    model = AutoExtractor.from_pretrained(model_name)
    architecture = getattr(model, "architecture", None)
    keep_empty = val_file is not None
    examples = [to_example(item, specs)
                for item in restrict(load_samples(data_file, model.processor), labels, keep_empty)]
    val_examples, val_samples = [], []
    if val_file is not None:
        val_samples = restrict(load_samples(val_file, model.processor), labels, keep_empty)
        val_examples = [to_example(item, specs) for item in val_samples]
    elif val_split > 0:
        random.Random(seed).shuffle(examples)
        n_val = max(1, round(len(examples) * val_split))
        examples, val_examples = examples[n_val:], examples[:n_val]
    settings = dict(
        output_dir=str(out_dir), experiment_name=out_dir.name, num_epochs=epochs, seed=seed,
        batch_size=batch_size, gradient_accumulation_steps=effective_batch // batch_size, encoder_lr=1e-5, task_lr=5e-4,
        use_lora=True, lora_r=8, lora_alpha=16.0, lora_dropout=0.0, lora_target_modules=["encoder"],
        save_adapter_only=True, logging_steps=50,
        **(dict(eval_strategy="epoch", save_best=True, metric_for_best="eval_f1" if select == "f1" else "eval_loss",
                greater_is_better=select == "f1",
                early_stopping=True, early_stopping_patience=patience) if val_examples else dict(eval_strategy="no")),
    )
    # GLiNER2.5 (boundary) trains in bf16, GLiNER2 (span) in fp16
    settings.update(fp16=architecture != "boundary", bf16=architecture == "boundary")

    logger.info("Training the adapter on %d examples, %d for validation (%s, %s)", len(examples), len(val_examples),
                model_name, architecture)
    class Trainer(GLiNER2Trainer):
        def _check_early_stopping(self, metrics, prev_best=None) -> bool:
            """ No early stop before --min-epochs (a noisy first epoch must not end the run). """
            if metrics.get("epoch", 0) + 1 < min_epochs:
                return False
            return super()._check_early_stopping(metrics, prev_best)

        def _log_metrics(self, metrics, prefix: str = "") -> None:
            """ The trainer only puts the train loss on its progress bar and never prints the eval metrics. """
            super()._log_metrics(metrics, prefix)
            if prefix == "eval" and isinstance(metrics, dict):
                logger.info("Validation, epoch %.0f: %s", metrics.get("epoch", 0), "  ".join(
                    f"{key.removeprefix('eval_')}={value:.4f}" for key, value in metrics.items()
                    if key not in ("step", "epoch") and isinstance(value, float)))

    metric = None
    if select == "f1" and val_samples:
        metric = make_f1_metric(val_samples, specs, labels or sorted({k for s in val_samples for k in s["entities"]}))
    trainer = Trainer(model=model, config=TrainingConfig(**settings), compute_metrics=metric)
    results = trainer.train(train_data=examples, eval_data=val_examples or None)
    logger.info("Adapter done in %.0f s", results["total_time_seconds"])

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return out_dir / ("best" if val_examples and (out_dir / "best").exists() else "final")


def main(argv: list[str] | None = None) -> int:
    domains = load_domains()
    parser = argparse.ArgumentParser(description="Train BelHisFirm LoRA adapters for GLiNER2.5.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="GLiNER2.5 base checkpoint")
    parser.add_argument("--out", required=True, type=Path,
                        help="Folder for the adapters: one subfolder per domain, or the adapter itself with --single")
    parser.add_argument("--domains", nargs="+", choices=list(domains), default=list(domains), help="Domains to train")
    parser.add_argument("--show-dropped", action="store_true",
                        help="Only list the entities of train.json that are dropped before training, with the reason, and exit")
    parser.add_argument("--single", action="store_true", help="Train one adapter on all entity types instead")
    parser.add_argument("--types", nargs="+", default=None,
                        help="Train one adapter (in --out itself) on exactly these entity types")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder with train.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="Fraction of train.json held out for validation, early stopping and the best epoch (0 = none)")
    parser.add_argument("--patience", type=int, default=3, help="Epochs without a better eval loss before stopping")
    parser.add_argument("--select", choices=["loss", "f1"], default="loss",
                        help="Best epoch by the validation loss (default) or by the validation F1 (extraction)")
    parser.add_argument("--min-epochs", type=int, default=1, help="No early stopping before this many epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1, choices=[1, 2, 4, 8, 16],
                        help="Per step, the records are long so 4 does not fit in 24 GB, gradients are accumulated up to "
                             "--effective-batch")
    parser.add_argument("--effective-batch", type=int, default=16, help="Samples per optimizer step")
    parser.add_argument("--val-file", type=Path, default=None,
                        help="Validation samples (val.json of gliner_trainset) instead of --val-split; also keeps the "
                             "samples without entities as negatives")
    parser.add_argument("--desc", default=None,
                        help="Train with the entity descriptions of gliner_schema_eval: full, noexamples, or a "
                             "--desc-file stem; default none (plain labels, the old behaviour)")
    parser.add_argument("--desc-file", type=Path, nargs="*", default=[],
                        help="Schema variant files whose descriptions --desc may name (by file stem)")
    parser.add_argument("--names", default="snake", choices=["snake", "spaced", "french", "bilingual"],
                        help="Entity type names the model is given (as gliner_schema_eval), with --desc")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.show_dropped:
        from gliner2 import AutoExtractor

        dropped: list[dict] = []
        load_samples(args.data_dir / "train.json", AutoExtractor.from_pretrained(args.model).processor, dropped)
        show_dropped(dropped)
        return 0

    specs = None
    if args.desc is not None:
        from src.processors.text_processor.entity_extractor import SCHEMA_PATH
        from src.utils.gliner_utils.blocks import load_labels
        from src.utils.gliner_utils.gliner_schema_eval import entity_specs

        extra = {path.stem: load_labels(path) for path in args.desc_file}
        specs = entity_specs(SCHEMA_PATH, args.desc, args.names, extra)
    jobs = {None: args.types} if args.single or args.types else {domain: domains[domain] for domain in args.domains}
    for domain, labels in jobs.items():
        logger.info("Adapter: %s", f"{domain} ({', '.join(labels)})" if domain else "all entity types")
        out = args.out / domain if domain else args.out
        out.mkdir(parents=True, exist_ok=True)
        manifest = args.data_dir / "manifest.json"
        (out / "train_config.json").write_text(json.dumps({
            "model": args.model, "desc": args.desc or "none", "names": args.names if specs else "snake",
            "desc_files": [str(p) for p in args.desc_file], "labels": labels, "data_dir": str(args.data_dir),
            "val_file": str(args.val_file) if args.val_file else None, "epochs": args.epochs, "seed": args.seed,
            "batch_size": args.batch_size, "effective_batch": args.effective_batch, "select": args.select,
            "min_epochs": args.min_epochs, "patience": args.patience,
            "manifest": json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        final = train_adapter(args.model, args.data_dir / "train.json", out, args.epochs, args.seed, args.batch_size,
                              args.effective_batch, args.val_split, args.patience, labels, specs, args.val_file,
                              args.select, args.min_epochs)
        logger.info("Saved %s", final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
