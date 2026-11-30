""" Which zero-shot GLiNER configuration (schema wording, label names, pass structure, model, thresholds) extracts the
    entities best? Scores them on the ground truth of a Label Studio export, split in a dev set (every choice is made on
    it) and a held-out test set (scored once, with --final).

    uv run python -m src.utils.gliner_utils.gliner_schema_eval --dry-run          # split and plan, no model
    uv run python -m src.utils.gliner_utils.gliner_schema_eval                    # coordinate search on the dev set
    uv run python -m src.utils.gliner_utils.gliner_schema_eval --final            # also baseline vs best on the test set
    uv run python -m src.utils.gliner_utils.gliner_schema_eval --extra-schema my_schema.json   # one more description set

    The search varies one axis at a time and keeps the best value (by dev F1 at the best global threshold):
      desc       description of the entity types: full (schema), none, noexamples (the "e.g." lists left out)
      names      label name given to the model: snake (as in the schema), spaced (person_name -> person name), french
      structure  one pass with all types, or one pass per domain of the schema
      model      GLiNER2.5 (fastino/gliner2.5-multi-v1), GLiNER2 (fastino/gliner2-multi-v1)
    Every run extracts at a low confidence once and keeps the confidences, so the global thresholds and the per-type
    thresholds are applied afterwards, without running the model again.

    A prediction is correct when its (type, normalised text) is in the gold entities of the sample (as in gliner_eval).
    Secondary scores on the test set: strict span F1 and the recall on the labels a human added or changed.
    Caveat: most gold labels are unedited pre-annotations of the base model, which favours the baseline.
"""

import argparse
import gc
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.processors.text_processor.entity_extractor import DEFAULT_MODEL, SCHEMA_PATH
from src.utils.gliner_utils.blocks import clean_value, load_domains, load_labels
from src.utils.gliner_utils.gliner_eval import bootstrap, norm, prf, score

logger = logging.getLogger(__name__)

DEFAULT_EXPORT = Path.home() / "Downloads" / "project-120-at-2026-11-30-13-35-72c5955f.json"
DEFAULT_OUT = Path("output/gliner_schema_eval")
MODELS = {"v25": DEFAULT_MODEL, "v2": "fastino/gliner2-multi-v1"}
LOW = 0.1  # confidence the model is run at, higher thresholds are applied afterwards
GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_SUPPORT = 10  # a per-type threshold is only tuned for types with this many gold entities in dev
DESCS = ("full", "none", "noexamples")
NAMES = ("snake", "spaced", "french", "bilingual")
STRUCTURES = ("single", "domain")
FRENCH = {
    "date": "date", "time_period": "durée", "organization_name": "nom de société", "corporate_body": "organe de société",
    "legal_structure": "forme juridique", "business_activity": "objet social", "office_type": "type de siège",
    "legal_act": "acte juridique", "deed_number": "numéro d'acte", "archive_reference": "référence d'archive",
    "person": "personne", "honorific_title": "titre honorifique", "occupation": "profession",
    "corporate_position": "fonction", "number_of_shares": "nombre d'actions", "number_of_votes": "nombre de voix",
    "share_class": "catégorie d'actions", "share_nominal_value": "valeur nominale de l'action",
    "capital_category": "catégorie de capital", "capital_nominal_value": "montant du capital", "country": "pays",
    "city": "ville", "street_address": "adresse", "building_name": "nom de bâtiment",
}
DUTCH = {
    "date": "datum", "time_period": "duur", "organization_name": "naam van vennootschap", "corporate_body": "orgaan",
    "legal_structure": "rechtsvorm", "business_activity": "maatschappelijk doel", "office_type": "type zetel",
    "legal_act": "rechtshandeling", "deed_number": "aktenummer", "archive_reference": "archiefverwijzing",
    "person": "persoon", "honorific_title": "aanspreektitel", "occupation": "beroep", "corporate_position": "functie",
    "number_of_shares": "aantal aandelen", "number_of_votes": "aantal stemmen", "share_class": "soort aandelen",
    "share_nominal_value": "nominale waarde van het aandeel", "capital_category": "soort kapitaal",
    "capital_nominal_value": "bedrag van het kapitaal", "country": "land", "city": "stad", "street_address": "adres",
    "building_name": "naam van gebouw",
}


def lang_of(text: str) -> str:
    """ Rough language of a text, fr or nl, from words only one of the languages has (the texts are one of the two). """
    words = re.findall(r"\w+", text.lower())
    fr = sum(w in {"la", "le", "les", "des", "du", "et", "une", "par", "au", "aux", "est", "pour", "dans", "que", "qui", "sur", "avec", "société", "anonyme", "assemblée", "générale"} for w in words)
    nl = sum(w in {"het", "een", "van", "en", "op", "voor", "met", "door", "aan", "zijn", "dat", "die", "naamlooze", "vennootschap", "vergadering", "heer", "heeren", "te", "der", "den"} for w in words)
    return "nl" if nl > fr else "fr"


# ---------------------------------------------------------------- data

def load_gold(export: Path, labels: set[str]) -> tuple[list[dict], dict]:
    """ Samples {text, entities: {label: [texts]}, spans: [(label, start, end, origin)]} of the latest finished
        annotation of every task, and the counts of what was dropped. """
    tasks = json.loads(export.read_text(encoding="utf-8"))
    samples, dropped, unknown = [], 0, Counter()
    for task in tasks:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        if not done:
            dropped += 1
            continue
        entities: dict[str, list[str]] = defaultdict(list)
        spans = []
        for r in done[-1]["result"]:
            if r.get("type") != "labels":
                continue
            value = r["value"]
            text = clean_value(value["text"])
            for label in value.get("labels", []):
                if label not in labels:
                    unknown[label] += 1
                    continue
                if text and text not in entities[label]:
                    entities[label].append(text)
                spans.append((label, value["start"], value["end"], r.get("origin", "")))
        samples.append({"text": task["data"]["text"], "entities": dict(entities), "spans": spans})
    return samples, {"dropped_empty": dropped, "unknown_labels": dict(unknown)}


def split(samples: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """ Dev/test, about half each, so that every entity type is spread over both: the samples with the rarest types go
        first, each to the split that has fewer of its types so far. """
    freq = Counter(label for s in samples for label in s["entities"])
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: min((freq[label] for label in samples[i]["entities"]), default=10 ** 9))
    parts: list[list[int]] = [[], []]
    seen = [Counter(), Counter()]
    for i in order:
        labels = list(samples[i]["entities"])
        load = [sum(seen[k][label] / freq[label] for label in labels) for k in (0, 1)]
        k = 0 if (load[0], len(parts[0])) <= (load[1], len(parts[1])) else 1
        parts[k].append(i)
        seen[k].update(labels)
    dev, test = (sorted(p) for p in parts)
    return [samples[i] for i in dev], [samples[i] for i in test]


# ---------------------------------------------------------------- configurations

def entity_specs(schema: Path, desc: str, names: str, extra: dict[str, dict] | None) -> dict[str, dict]:
    """ canonical type -> {name: what the model is given as label, description} """
    base = load_labels(schema)
    out = {}
    for label, spec in base.items():
        text = spec.get("description", "")
        if desc == "none":
            text = ""
        elif desc == "noexamples":
            text = re.sub(r"\s*\(e\.g\.,[^)]*\)", "", text).strip()
        elif desc in (extra or {}):
            text = extra[desc].get(label, {}).get("description", text)
        name = {"snake": label, "spaced": label.replace("_", " "), "french": FRENCH[label],
                "bilingual": f"{FRENCH[label]} / {DUTCH[label]}"}[names]
        out[label] = {"name": name, "description": text}
    assert len({s["name"] for s in out.values()}) == len(out), "label names are not unique"
    return out


class Runner:
    """ One loaded model, extracts the entities of texts for a configuration at the low confidence. """

    def __init__(self, model_name: str) -> None:
        import torch
        from gliner2 import AutoExtractor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s on %s", model_name, device)
        self.model = AutoExtractor.from_pretrained(model_name, map_location=device)

    def extract(self, texts: list[str], specs: dict[str, dict], passes: list[list[str]]) -> list[list[dict]]:
        back = {spec["name"]: label for label, spec in specs.items()}
        results: list[list[dict]] = [[] for _ in texts]
        for labels in passes:
            entities = {specs[label]["name"]: {"description": specs[label]["description"], "threshold": LOW}
                        for label in labels}
            schema = self.model.create_schema().entities(entities)
            found = self._batch(texts, schema)
            for number, result in enumerate(found):
                for name, items in result.get("entities", {}).items():
                    for e in items:
                        results[number].append({"label": back[name], "text": e["text"], "start": e["start"],
                                                "end": e["end"], "confidence": float(e["confidence"])})
        return results

    def _batch(self, texts: list[str], schema) -> list[dict]:
        """ Small batches for a 4 GB GPU, one text at a time when even that runs out of memory. """
        import torch

        for size in (2, 1):
            try:
                return self.model.batch_extract_long(texts, schema, batch_size=size, threshold=LOW,
                                                     include_confidence=True, include_spans=True)
            except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
                if size == 1 or "out of memory" not in str(error).lower():
                    raise
                gc.collect()
                torch.cuda.empty_cache()
        raise RuntimeError("unreachable")

    def close(self) -> None:
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def passes_of(structure: str, schema: Path) -> list[list[str]]:
    return list(load_domains(schema).values()) if structure == "domain" else [list(load_labels(schema))]


# ---------------------------------------------------------------- scoring

def predicted(raw: list[list[dict]], thresholds: dict[str, float]) -> list[set]:
    return [{(e["label"], norm(e["text"])) for e in sample if e["confidence"] >= thresholds[e["label"]]} for sample in raw]


def global_thresholds(labels, t: float) -> dict[str, float]:
    return {label: t for label in labels}


def f1_at(samples, raw, labels, thresholds) -> float:
    counts, _ = score(samples, predicted(raw, thresholds), set(labels))
    return prf(counts.get("ALL", Counter()))[2]


def best_global(samples, raw, labels) -> tuple[float, float]:
    """ (threshold, F1) of the best global threshold. """
    return max(((t, f1_at(samples, raw, labels, global_thresholds(labels, t))) for t in GRID), key=lambda x: (x[1], -abs(x[0] - 0.5)))


def tune_per_type(samples, raw, labels, fallback: float) -> dict[str, float]:
    """ The threshold of every type with enough support in the samples that gives its best F1, the fallback otherwise. """
    support = Counter(label for s in samples for label in s["entities"] for _ in s["entities"][label])
    out = {}
    for label in labels:
        if support[label] < MIN_SUPPORT:
            out[label] = fallback
            continue
        scores = []
        for t in GRID:
            counts, _ = score(samples, predicted(raw, global_thresholds(labels, t)), {label})
            scores.append((prf(counts.get(label, Counter()))[2], -abs(t - fallback), t))
        out[label] = max(scores)[2]
    return out


def strict_spans(samples, raw, thresholds) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for s, preds in zip(samples, raw):
        gold = {(label, start, end) for label, start, end, _ in s["spans"]}
        pred = {(e["label"], e["start"], e["end"]) for e in preds if e["confidence"] >= thresholds[e["label"]]}
        tp, fp, fn = tp + len(gold & pred), fp + len(pred - gold), fn + len(gold - pred)
    return prf(Counter(tp=tp, fp=fp, fn=fn))


def manual_recall(samples, pred_sets) -> tuple[int, int]:
    """ (found, total) of the gold entities a human added or changed (origin is not an untouched prediction). """
    found = total = 0
    for s, pred in zip(samples, pred_sets):
        for label, start, end, origin in s["spans"]:
            if origin != "prediction":
                total += 1
                found += (label, norm(s["text"][start:end])) in pred
    return found, total


def errors_report(samples, raw, thresholds, labels) -> str:
    """ Markdown: per type the most frequent false positives and misses, boundary-only mismatches, type confusions. """
    fps, fns = defaultdict(Counter), defaultdict(Counter)
    boundary, confusion = Counter(), Counter()
    for s, preds in zip(samples, raw):
        pred = {(e["label"], norm(e["text"])) for e in preds if e["confidence"] >= thresholds[e["label"]]}
        gold = {(label, norm(t)) for label, texts in s["entities"].items() for t in texts}
        for label, text in pred - gold:
            fps[label][text] += 1
        for label, text in gold - pred:
            fns[label][text] += 1
            if any(l2 == label and (text in t2 or t2 in text) for l2, t2 in pred - gold):
                boundary[label] += 1
            for l2, t2 in pred:
                if t2 == text and l2 != label:
                    confusion[(label, l2)] += 1
    lines = ["# Error analysis (dev set)\n", "## Confusions (gold type -> predicted type, same text)\n"]
    lines += [f"- {a} -> {b}: {n}" for (a, b), n in confusion.most_common(15)] or ["- none"]
    lines += ["\n## Misses with a boundary-only mismatch (a wrong-boundary prediction of the same type exists)\n"]
    lines += [f"- {label}: {n}" for label, n in boundary.most_common()] or ["- none"]
    for label in labels:
        if fps[label] or fns[label]:
            lines.append(f"\n## {label}\n")
            lines.append("False positives: " + "; ".join(f"{t!r} x{n}" for t, n in fps[label].most_common(8)))
            lines.append("\nMisses: " + "; ".join(f"{t!r} x{n}" for t, n in fns[label].most_common(8)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def support_table(dev, test, labels) -> str:
    cnt = lambda ss, l: sum(len(s["entities"].get(l, [])) for s in ss)
    return "\n".join(f"  {label:<26}dev {cnt(dev, label):>4}  test {cnt(test, label):>4}" for label in labels)


def run_config(cfg: dict, samples, split_name: str, schema: Path, out: Path, extra, runners: dict) -> list[list[dict]]:
    """ Raw predictions (cached on disk) of a configuration on a set of samples. """
    key = "__".join(cfg.values()) + f"__{split_name}"
    path = out / "cache" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if cfg["model"] not in runners:
        for old in runners.values():
            old.close()
        runners.clear()
        runners[cfg["model"]] = Runner(MODELS[cfg["model"]])
    specs = entity_specs(schema, cfg["desc"], cfg["names"], extra)
    raw = runners[cfg["model"]].extract([s["text"] for s in samples], specs, passes_of(cfg["structure"], schema))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-shot GLiNER configuration search on a Label Studio export.")
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--extra-schema", type=Path, nargs="*", default=[],
                        help="More schema files whose descriptions are tried as extra `desc` values (named by file stem)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Show the split and the plan, run no model")
    parser.add_argument("--final", action="store_true", help="Also score the baseline and the best config on the test set")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    labels = list(load_labels(args.schema))
    samples, info = load_gold(args.export, set(labels))
    dev, test = split(samples, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("dev", dev), ("test", test)):
        (args.out / f"{name}.json").write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(samples)} samples with gold ({info['dropped_empty']} empty tasks dropped); dev {len(dev)}, test {len(test)}")
    if info["unknown_labels"]:
        print(f"WARNING labels not in the schema, ignored: {info['unknown_labels']}")
    print(support_table(dev, test, labels))

    extra = {p.stem: load_labels(p) for p in args.extra_schema}
    descs = (*DESCS, *extra)
    axes = [("desc", descs), ("names", NAMES), ("structure", STRUCTURES), ("model", tuple(MODELS))]
    baseline = {"model": "v25", "desc": "full", "names": "snake", "structure": "single"}
    print(f"\nBaseline {baseline}, then one axis at a time: " + ", ".join(f"{a}={list(v)}" for a, v in axes))
    if args.dry_run:
        return 0

    runners: dict[str, Runner] = {}
    log, best = [], dict(baseline)
    trial_raw: dict[str, list] = {}

    def trial(cfg: dict) -> float:
        name = "|".join(cfg.values())
        if name not in trial_raw:
            trial_raw[name] = run_config(cfg, dev, "dev", args.schema, args.out, extra, runners)
            t, f1 = best_global(dev, trial_raw[name], labels)
            log.append({"config": dict(cfg), "threshold": t, "dev_f1": f1})
            print(f"  {name:<44} best global threshold {t:.1f}  dev F1 {f1:.3f}", flush=True)
        return next(r["dev_f1"] for r in log if r["config"] == cfg)

    print("\nSearch on the dev set")
    trial(best)
    for axis, values in axes:
        scores = {v: trial({**best, axis: v}) for v in values}
        best[axis] = max(scores, key=scores.get)
        print(f"-> {axis}: {best[axis]}", flush=True)

    best_name = "|".join(best.values())
    raw = trial_raw[best_name]
    t_global, f1_global = best_global(dev, raw, labels)
    per_type = tune_per_type(dev, raw, labels, t_global)
    f1_per_type = f1_at(dev, raw, labels, per_type)
    print(f"\nBest config {best}\n  global threshold {t_global:.1f}: dev F1 {f1_global:.3f}; "
          f"per-type thresholds: dev F1 {f1_per_type:.3f} (tuned on dev, optimistic)")
    for lang in ("fr", "nl"):
        idx = [i for i, smp in enumerate(dev) if lang_of(smp["text"]) == lang]
        part = [dev[i] for i in idx]
        if part:
            print(f"  {lang}: {len(part)} dev texts, F1 {f1_at(part, [raw[i] for i in idx], labels, global_thresholds(labels, t_global)):.3f}")
    (args.out / "best_config.json").write_text(json.dumps(
        {"config": best, "global_threshold": t_global, "per_type_thresholds": per_type, "trials": log}, indent=1), encoding="utf-8")
    (args.out / "errors_dev.md").write_text(errors_report(dev, raw, global_thresholds(labels, t_global), labels), encoding="utf-8")
    print(f"Wrote {args.out / 'best_config.json'} and errors_dev.md")

    if args.final:
        final(args, dev, test, labels, best, t_global, per_type, extra, runners)
    for runner in runners.values():
        runner.close()
    return 0


def final(args, dev, test, labels, best, t_global, per_type, extra, runners) -> None:
    """ Baseline and best config on the test set, once. The baseline is the schema as it is at threshold 0.5. """
    base_cfg = {"model": "v25", "desc": "full", "names": "snake", "structure": "single"}
    runs = {
        "baseline": (run_config(base_cfg, test, "test", args.schema, args.out, extra, runners), global_thresholds(labels, 0.5)),
        "best_global": (run_config(best, test, "test", args.schema, args.out, extra, runners), global_thresholds(labels, t_global)),
    }
    runs["best_per_type"] = (runs["best_global"][0], per_type)
    results, per_sample, rows = {}, {}, []
    for name, (raw, thresholds) in runs.items():
        pred = predicted(raw, thresholds)
        results[name], per_sample[name] = score(test, pred, set(labels))
        sp, sr, sf = strict_spans(test, raw, thresholds)
        found, total = manual_recall(test, pred)
        p, r, f = prf(results[name]["ALL"])
        rows.append(f"| {name} | {p:.3f} | {r:.3f} | {f:.3f} | {sf:.3f} | {found}/{total} |")
    from src.utils.gliner_utils.gliner_eval import report
    print("\nTest set")
    report(results, labels)
    bootstrap(per_sample, "baseline")
    table = ("| run | P | R | F1 (text) | F1 (strict span) | recall on manual/edited labels |\n|---|---|---|---|---|---|\n"
             + "\n".join(rows))
    print("\n" + table)
    (args.out / "summary.md").write_text(
        f"# GLiNER zero-shot configuration search\n\nBest config: `{best}`, global threshold {t_global:.1f}\n\n"
        f"Test set ({len(test)} samples), the config was chosen on dev ({len(dev)} samples).\n\n{table}\n\n"
        "Most gold labels are unedited pre-annotations of the base model, which favours the baseline.\n", encoding="utf-8")
    (args.out / "results.json").write_text(json.dumps(
        {name: {label: dict(c) | dict(zip(("precision", "recall", "f1"), prf(c))) for label, c in counts.items()}
         for name, counts in results.items()}, indent=1), encoding="utf-8")
    print(f"Wrote summary.md and results.json to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
