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
from dataclasses import dataclass, field
from pathlib import Path

from src.processors.text_processor.entity_extractor import DEFAULT_MODEL, SCHEMA_PATH
from src.utils.gliner_utils.blocks import clean_value, load_domains, load_labels
from src.utils.gliner_utils.conventions import (ARTICLE_TYPES, BARE_SOCIETE, COURT, LEXICON, LEXICON_WORD, MERGE,
                                                NATIONALITY, NOT_AN_ORG, ORG_TYPES, body_end, court_start,
                                                clean_org_name, legal_prefix_start, longest, seat_with_place,
                                                COURT_NAME, DUTCH_COURT, is_firm, org_relabel, ARCHIVE_REF,
                                                archive_span, deed_span, legal_act_span, NOT_CAPITAL_KIND,
                                                PERCENT, SECURITY, VOTES, date_span, money_kind, period_kind,
                                                shares_end, FOUR_TAGS, TO_FOUR, amount_span, quantity_span,
                                                CAPITAL_KIND, SECURITY_TYPES, capital_mention,
                                                unquote,
                                                clean_street, is_role_mention, strip_bracket,
                                                lexicon_type, qualifier_end, split_titles, strip_article,
                                                strip_title)
from src.utils.gliner_utils.gliner_eval import bootstrap, norm, prf, score

logger = logging.getLogger(__name__)

DEFAULT_EXPORT = Path.home() / "Downloads" / "project-120-at-2026-11-30-13-35-72c5955f.json"
DEFAULT_OUT = Path("output/gliner_schema_eval")
MODELS = {"v25": DEFAULT_MODEL, "v2": "fastino/gliner2-multi-v1"}
ADAPTERS: dict[str, Path] = {}  # model key -> LoRA adapter folder, registered by gliner_compare --adapter
LOW = 0.1  # confidence the model is run at, higher thresholds are applied afterwards
GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_SUPPORT = 10  # a per-type threshold is only tuned for types with this many gold entities in dev
DESCS = ("full", "none", "noexamples")
NAMES = ("snake", "spaced", "french", "bilingual")
STRUCTURES = ("single", "domain")  # also "scope" (one pass with exactly the scored types), for adapters
FRENCH = {
    "date": "date", "time_period": "durée", "organization_name": "nom de société", "corporate_body": "organe de société",
    "legal_structure": "forme juridique", "business_activity": "objet social", "office_type": "type de siège",
    "legal_act": "acte juridique", "deed_number": "numéro d'acte", "archive_reference": "référence d'archive",
    "person": "personne", "honorific_title": "titre honorifique", "occupation": "profession",
    "corporate_position": "fonction", "number_of_shares": "nombre d'actions", "number_of_votes": "nombre de voix",
    "share_class": "catégorie d'actions", "share_nominal_value": "valeur nominale de l'action",
    "capital_category": "catégorie de capital", "capital_nominal_value": "montant du capital", "country": "pays",
    "city": "ville", "street_address": "adresse", "building_name": "nom de bâtiment",
    "quantity": "nombre d'actions ou de voix", "security": "titre", "amount": "montant",
}
DUTCH = {
    "date": "datum", "time_period": "duur", "organization_name": "naam van vennootschap", "corporate_body": "orgaan",
    "legal_structure": "rechtsvorm", "business_activity": "maatschappelijk doel", "office_type": "type zetel",
    "legal_act": "rechtshandeling", "deed_number": "aktenummer", "archive_reference": "archiefverwijzing",
    "person": "persoon", "honorific_title": "aanspreektitel", "occupation": "beroep", "corporate_position": "functie",
    "number_of_shares": "aantal aandelen", "number_of_votes": "aantal stemmen", "share_class": "soort aandelen",
    "share_nominal_value": "nominale waarde van het aandeel", "capital_category": "soort kapitaal",
    "capital_nominal_value": "bedrag van het kapitaal", "country": "land", "city": "stad", "street_address": "adres",
    "building_name": "naam van gebouw", "quantity": "aantal aandelen of stemmen", "security": "effect",
    "amount": "bedrag",
}


def lang_of(text: str) -> str:
    """ Rough language of a text, fr or nl, from words only one of the languages has (the texts are one of the two). """
    words = re.findall(r"\w+", text.lower())
    fr = sum(w in {"la", "le", "les", "des", "du", "et", "une", "par", "au", "aux", "est", "pour", "dans", "que", "qui", "sur", "avec", "société", "anonyme", "assemblée", "générale"} for w in words)
    nl = sum(w in {"het", "een", "van", "en", "op", "voor", "met", "door", "aan", "zijn", "dat", "die", "naamlooze", "vennootschap", "vergadering", "heer", "heeren", "te", "der", "den"} for w in words)
    return "nl" if nl > fr else "fr"


# ---------------------------------------------------------------- data

def load_gold(export: Path, labels: set[str], scope: set[str] | None = None, clean: bool = False,
              merge: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    """ Samples {text, entities: {label: [texts]}, spans: [(label, start, end, origin)]} of the latest finished
        annotation of every task, and the counts of what was dropped. Only the types in `scope` (default: all labels)
        are kept; labels outside the schema are counted as unknown. A text seen before (duplicate task) is skipped.
        clean: occupations and positions lose their article (conventions.strip_article). merge: label -> label it is
        scored as (e.g. corporate_position -> occupation), applied before the scope. """
    merge = merge or {}
    scope = labels if scope is None else scope
    tasks = json.loads(export.read_text(encoding="utf-8"))
    samples, dropped, duplicates, unknown, seen = [], 0, 0, Counter(), set()
    for task in tasks:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        if not done:
            dropped += 1
            continue
        if task["data"]["text"] in seen:
            duplicates += 1
            continue
        seen.add(task["data"]["text"])
        entities: dict[str, list[str]] = defaultdict(list)
        spans = []
        for r in done[-1]["result"]:
            if r.get("type") != "labels":
                continue
            value = r["value"]
            raw = value["text"].replace("\\n", "\n")
            for label in value.get("labels", []):
                if label not in labels:
                    unknown[label] += 1
                text, start = clean_value(raw), value["start"]
                if clean:
                    text, start = strip_article(label, text, start + len(raw) - len(raw.lstrip()))
                label = merge.get(label, label)
                if label not in scope:
                    continue
                if text and text not in entities[label]:
                    entities[label].append(text)
                spans.append((label, start, start + len(text) if clean else value["end"], r.get("origin", "")))
        samples.append({"task": task.get("id"), "text": task["data"]["text"], "entities": dict(entities), "spans": spans})
    return samples, {"dropped_empty": dropped, "duplicates": duplicates, "unknown_labels": dict(unknown)}


def align(part: list[dict], samples: list[dict]) -> list[dict]:
    """ The samples (of a cleaned export) of the tasks in part (made from the original export), by task id. A task whose
        labels were all removed by the cleanup is an empty sample (no entities), not a missing one. """
    by_task = {s["task"]: s for s in samples}
    return [by_task.get(s["task"]) or {**s, "entities": {}, "spans": []} for s in part]


def split_scope(spec: str, scope: set[str] | None, schema: Path = SCHEMA_PATH) -> set[str] | None:
    """ The types a dev/test split is made on: `scope` (the scored types), `all` (all types), or domain names
        (comma-separated, e.g. `person`): one split for every domain keeps the dev and test texts the same. """
    if spec == "scope":
        return scope
    if spec == "all":
        return None
    domains = load_domains(schema)
    return {label for name in spec.split(",") for label in domains[name]}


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

    def __init__(self, model_name: str, adapter: Path | None = None) -> None:
        import torch
        from gliner2 import AutoExtractor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s on %s%s", model_name, device, f" with the adapter {adapter}" if adapter else "")
        self.model = self.base = AutoExtractor.from_pretrained(model_name, map_location=device)
        if adapter is not None:
            from peft import PeftModel

            from src.processors.text_processor.entity_extractor import find_adapter

            self.model = PeftModel.from_pretrained(self.base, str(find_adapter(adapter)))
            self.model.eval()

    def extract(self, texts: list[str], specs: dict[str, dict], passes: list[list[str]]) -> list[list[dict]]:
        back = {spec["name"]: label for label, spec in specs.items()}
        results: list[list[dict]] = [[] for _ in texts]
        for labels in passes:
            entities = {specs[label]["name"]: {"description": specs[label]["description"], "threshold": LOW}
                        for label in labels}
            schema = self.base.create_schema().entities(entities)
            found = self._batch(texts, schema)
            for number, result in enumerate(found):
                for name, items in result.get("entities", {}).items():
                    for e in items:
                        results[number].append({"label": back[name], "text": e["text"], "start": e["start"],
                                                "end": e["end"], "confidence": float(e["confidence"])})
        return results

    def _batch(self, texts: list[str], schema) -> list[dict]:
        """ Batch of 4, one text at a time on a CUDA OOM. Unified memory (GB10) is OOM-killed before torch raises, so keep it small. """
        import torch

        for size in (4, 1):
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
        del self.model, self.base
        gc.collect()
        torch.cuda.empty_cache()


def passes_of(structure: str, schema: Path, scope: set[str] | None = None) -> list[list[str]]:
    """ single: one pass with all types of the schema. domain: one pass per domain, only the domains holding a type of
        `scope` when given (with --types person ... that is one person-only pass). """
    if structure == "scope":  # one pass with exactly these types (an adapter trained on them)
        return [[label for label in load_labels(schema) if scope is None or label in scope]]
    if structure != "domain":
        return [list(load_labels(schema))]
    return [labels for labels in load_domains(schema).values() if scope is None or scope & set(labels)]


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


@dataclass
class Post:
    """ Post-processing of the model output (the cache keeps the raw output) and where the cache lives. """
    cache: Path  # directory holding cache/
    strip_titles: bool = False  # person spans lose a leading title, `M` honorifics get their period (conventions)
    merge: dict[str, str] = field(default_factory=dict)  # label -> label it is scored as
    cache_only: bool = False  # never load a model: fail when a prediction is not cached
    rules: bool = False  # roles lose determiners, get their qualifier and the lexicon type; combined titles split
    lexicon_recall: bool = False  # add the lexicon words no prediction covers (confidence 1)

    def apply(self, raw: list[list[dict]], scope: set[str] | None, texts: list[str]) -> list[list[dict]]:
        out = []
        for sample, full in zip(raw, texts):
            kept = []
            for e in sample:
                if scope is not None and e["label"] not in scope and TO_FOUR.get(e["label"]) not in scope:
                    continue
                if self.strip_titles:
                    text, start = strip_title(e["label"], e["text"], e["start"])
                    e = {**e, "text": text, "start": start}
                    if (e["label"] == "honorific_title" and e["text"].lower() in ("m", "mm", "mr")
                            and full[e["end"]:e["end"] + 1] == "."):  # `M` -> `M.`, as in the gold
                        e = {**e, "text": e["text"] + ".", "end": e["end"] + 1}
                if self.rules and scope is not None and "organization_name" in scope and e["label"] == "person" \
                        and is_firm(e["text"]):  # a firm (`Van Cutsem fils et Cie`) is an organisation
                    e = {**e, "label": "organization_name"}
                kept += self._rules(e, full) if self.rules else [e]
            if self.rules and scope is not None and "organization_name" in scope:  # every court is a name
                for pattern in (COURT_NAME, DUTCH_COURT):
                    for match in pattern.finditer(full):
                        s, end = match.span()
                        if any(e["label"] == "organization_name" and e["start"] <= s and end <= e["end"]
                               and e["confidence"] >= 0.5 for e in kept):
                            continue  # already found as (part of) a name
                        kept = [e for e in kept if not (s <= e["start"] and e["end"] <= end and e["label"] != "city")]
                        kept.append({"label": "organization_name", "text": match.group(0), "start": s, "end": end,
                                     "confidence": 1.0})
            if self.rules and scope is not None and "number_of_votes" in scope:  # every `N voix` is a number of votes
                for match in VOTES.finditer(full):
                    s, end = match.span()
                    kept = [e for e in kept if not (e["start"] < end and s < e["end"] and e["label"] in (
                        "number_of_votes", "number_of_shares", "share_nominal_value", "capital_nominal_value",
                        "amount", "date"))]
                    kept.append({"label": "number_of_votes", "text": match.group(0), "start": s, "end": end,
                                 "confidence": 1.0})
            if self.rules and scope is not None and "capital_category" in scope:  # every kind of capital
                covered = [(e["start"], e["end"]) for e in kept if e["label"] in SECURITY_TYPES | FOUR_TAGS]
                for match in CAPITAL_KIND.finditer(full):
                    s, end = match.span()
                    if not any(a < end and s < b for a, b in covered) and capital_mention(full, s):
                        kept.append({"label": "capital_category", "text": match.group(0), "start": s, "end": end,
                                     "confidence": 1.0})
                        covered.append((s, end))
            if self.rules and scope is not None and "archive_reference" in scope:  # every stamp reference
                for match in ARCHIVE_REF.finditer(full):
                    s, end = match.span()
                    kept = [e for e in kept if not (e["label"] in ("archive_reference", "deed_number")
                                                    and e["start"] < end and s < e["end"])]
                    kept.append({"label": "archive_reference", "text": match.group(0), "start": s, "end": end,
                                 "confidence": 1.0})
            if self.rules:  # the longest name: an organization_name inside a longer predicted one goes
                names = longest([(e["start"], e["end"]) for e in kept if e["label"] == "organization_name"])
                kept = [e for e in kept if e["label"] != "organization_name" or (e["start"], e["end"]) in names]
            if self.lexicon_recall and (scope is None or ARTICLE_TYPES & scope):
                covered = [(e["start"], e["end"]) for e in kept]
                for match in LEXICON_WORD.finditer(full):
                    s, end = match.span()
                    label = LEXICON[match.group(1).lower()]
                    if (scope is None or label in scope) and is_role_mention(full, s) \
                            and not any(a < end and s < b for a, b in covered):
                        kept.append({"label": label, "text": match.group(0), "start": s, "end": end,
                                     "confidence": 1.0})
            if scope is not None and FOUR_TAGS & scope:  # securities learned as 4 tags: map the finer types
                kept = [{**e, "label": TO_FOUR.get(e["label"], e["label"])} for e in kept]
                for i, e in enumerate(kept):  # spans first (a bare `50` gets its noun), then the noun check
                    if e["label"] in ("amount", "quantity"):
                        s, t = (amount_span if e["label"] == "amount" else quantity_span)(full, e["start"], e["end"])
                        kept[i] = {**e, "text": full[s:t], "start": s, "end": t}
                kept = [e for e in kept if e["label"] != "quantity" or re.search(  # a quantity has its noun
                    r"(?i)actions?|parts?|obligations?|coupures?|titres?|aandee?l|voix|stem|shares?", e["text"])]
                quantities = [(e["start"], e["end"]) for e in kept if e["label"] == "quantity"]
                kept = [e for e in kept if not (e["label"] == "security" and any(
                    a <= e["start"] and e["end"] <= b for a, b in quantities))]
            if scope is not None:  # rules may re-type an entity into a type that is not scored (e.g. amount)
                kept = [e for e in kept if e["label"] in scope]
            out.append([{**e, "label": self.merge.get(e["label"], e["label"])} for e in kept])
        return out

    @staticmethod
    def _rules(e: dict, full: str) -> list[dict]:
        label = e["label"]
        if label == "honorific_title" and (parts := split_titles(e["text"])):
            return [{**e, "text": e["text"][s:t], "start": e["start"] + s, "end": e["start"] + t} for s, t in parts]
        if label == "city":
            name = strip_bracket(e["text"])
            return [{**e, "text": name, "end": e["start"] + len(name)}]
        if label == "country" and NATIONALITY.match(e["text"].strip()):
            return []
        if label == "street_address":
            s, t = clean_street(e["text"], set())
            return [{**e, "text": e["text"][s:t], "start": e["start"] + s, "end": e["start"] + t}] if t > s else []
        if label == "date":
            span = date_span(full, e["start"], e["end"])
            return [{**e, "text": full[span[0]:span[1]], "start": span[0], "end": span[1]}] if span else []
        if label == "time_period":
            kind = period_kind(e["text"])
            return [{**e, "label": kind}] if kind else []
        if label == "number_of_shares":
            if PERCENT.search(e["text"]):
                return []
            end = shares_end(full, e["end"])
            return [{**e, "text": full[e["start"]:end], "end": end}]
        if label in ("share_nominal_value", "capital_nominal_value", "amount"):
            if PERCENT.search(e["text"]):
                return []
            kind = money_kind(full, e["start"], e["end"])
            if label == "capital_nominal_value" and kind != "share_nominal_value":
                kind = label
            return [{**e, "label": kind}]
        if label == "capital_category":
            label = "legal_structure" if NOT_CAPITAL_KIND.search(e["text"]) else \
                "share_class" if SECURITY.fullmatch(e["text"].strip()) else label
            return [{**e, "label": label}]
        if label == "legal_act":
            span = legal_act_span(full, e["start"], e["end"])
            return [{**e, "text": full[span[0]:span[1]], "start": span[0], "end": span[1]}] if span else []
        if label in ("archive_reference", "deed_number"):
            s, t = (archive_span if label == "archive_reference" else deed_span)(full, e["start"], e["end"])
            return [{**e, "text": full[s:t], "start": s, "end": t}] if t > s else []
        if label == "organization_name":
            label = org_relabel(label, e["text"])
        if label in ORG_TYPES:
            text, start = strip_article(label, e["text"], e["start"])
            end = e["end"]
            if NOT_AN_ORG.match(text.strip()) or (label == "legal_structure" and BARE_SOCIETE.match(text.strip())):
                return []
            if label == "legal_structure" and COURT.search(text):
                label = "organization_name"
            if label == "organization_name":
                span = clean_org_name(full, start, end)
                if span is None:
                    return []
                start, end = legal_prefix_start(full, span[0]), span[1]
            elif label == "corporate_body":
                end = body_end(full, end)
            elif label == "office_type" and re.fullmatch(r"si[èe]ges?", text.strip(), re.IGNORECASE) \
                    and not seat_with_place(full, end):
                return []
            return [{**e, "label": label, "text": full[start:end], "start": start, "end": end}] if end > start else []
        if label in ARTICLE_TYPES:
            text, start = strip_article(label, e["text"], e["start"])
            end = qualifier_end(full, e["end"])
            label = lexicon_type(text) or label
            return [{**e, "label": label, "text": full[start:end], "start": start, "end": end}]
        return [e]


def cache_path(cfg: dict, split_name: str, schema: Path, post: Post, scope: set[str] | None) -> Path:
    key = "__".join(cfg.values()) + f"__{split_name}"
    if passes_of(cfg["structure"], schema, scope) != passes_of(cfg["structure"], schema):
        key += "__" + "-".join(sorted(scope))  # a restricted run extracts something else than the full one
    return post.cache / "cache" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.json"


def run_config(cfg: dict, samples, split_name: str, schema: Path, post: Post, extra, runners: dict,
               scope: set[str] | None = None) -> list[list[dict]]:
    """ Predictions of a configuration on a set of samples (raw output cached on disk), only those of the types in
        `scope` (the extraction types, before a merge), post-processed. """
    passes = passes_of(cfg["structure"], schema, scope)
    path = cache_path(cfg, split_name, schema, post, scope)
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif post.cache_only:
        raise FileNotFoundError(f"--cache-only and no cached predictions: {path}")
    else:
        if cfg["model"] not in runners:
            for old in runners.values():
                old.close()
            runners.clear()
            runners[cfg["model"]] = Runner(MODELS[cfg["model"]], ADAPTERS.get(cfg["model"]))
        specs = entity_specs(schema, cfg["desc"], cfg["names"], extra)
        raw = runners[cfg["model"]].extract([s["text"] for s in samples], specs, passes)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    assert len(raw) == len(samples), f"cached predictions of {path} do not match the samples"
    return post.apply(raw, scope, [s["text"] for s in samples])


def per_type_table(samples, runs: dict[str, tuple[list, dict]], labels) -> str:
    """ Markdown: gold support and F1 of every run per type, and P / R / F1 of the last run. """
    support = Counter(label for s in samples for label in s["entities"] for _ in s["entities"][label])
    results = {name: score(samples, predicted(raw, th), set(labels))[0] for name, (raw, th) in runs.items()}
    last = list(runs)[-1]
    head = "| type | gold | " + " | ".join(f"{n} F1" for n in runs) + f" | {last} P | {last} R |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for label in sorted(labels, key=lambda l: -support[l]) + ["ALL"]:
        f1s = " | ".join(f"{prf(results[n].get(label, Counter()))[2]:.3f}" for n in runs)
        p, r, _ = prf(results[last].get(label, Counter()))
        n = sum(support.values()) if label == "ALL" else support[label]
        lines.append(f"| {label} | {n} | {f1s} | {p:.3f} | {r:.3f} |")
    return "\n".join(lines)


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
    parser.add_argument("--types", nargs="+", default=None,
                        help="Only score these entity types (e.g. the person domain); the gold of other types is ignored")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=None,
                        help="Search desc / names / structure once per model instead of model as the last axis")
    parser.add_argument("--check-export", type=Path, default=None,
                        help="Second export: score the baseline and the best config(s) on all of its tasks")
    parser.add_argument("--clean-gold", action="store_true",
                        help="Gold occupations and positions lose their article (le receveur -> receveur)")
    parser.add_argument("--strip-titles", action="store_true",
                        help="Predicted persons lose a leading title (M. Paul Nygh -> Paul Nygh), predicted M gets its period")
    parser.add_argument("--merge-occupation", action="store_true",
                        help="Score corporate_position as occupation (gold and predictions, after extraction)")
    parser.add_argument("--cache-from", type=Path, default=None,
                        help="Directory whose cache/ holds the raw predictions (default: --out)")
    parser.add_argument("--cache-only", action="store_true", help="Never load a model, fail on a missing prediction")
    parser.add_argument("--split-types", default="scope",
                        help="Types the dev/test split is made on: scope (--types), all, or domain names (person)")
    parser.add_argument("--split-export", type=Path, default=None,
                        help="Make the dev/test split on this export (e.g. the original of a cleaned --export) and map "
                             "it by task id, so the split and the cached predictions stay the same")
    args = parser.parse_args(argv)
    args.post = Post(cache=args.cache_from or args.out, strip_titles=args.strip_titles,
                     merge=dict(MERGE) if args.merge_occupation else {}, cache_only=args.cache_only)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    schema_labels = list(load_labels(args.schema))
    if args.types and (wrong := set(args.types) - set(schema_labels)):
        parser.error(f"--types not in the schema: {sorted(wrong)}")
    scope = set(args.types) if args.types else None  # the extracted types, before a merge
    labels = [label for label in schema_labels if (not args.types or label in args.types) and label not in args.post.merge]
    # The split is made on the gold as exported, so it (and the cached predictions per split) stay the same whatever
    # cleanup or merge is scored.
    plain, info = load_gold(args.split_export or args.export, set(schema_labels), split_scope(args.split_types, scope))
    samples, _ = load_gold(args.export, set(schema_labels), set(labels), args.clean_gold, args.post.merge)
    dev_plain, test_plain = split(plain, args.seed)
    dev, test = (align(part, samples) for part in (dev_plain, test_plain))
    conventions = {"clean_gold": args.clean_gold, "strip_titles": args.strip_titles, "merge": args.post.merge}
    if any(conventions.values()):
        print(f"Conventions: {conventions}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("dev", dev), ("test", test)):
        (args.out / f"{name}.json").write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(samples)} samples with gold ({info['dropped_empty']} empty tasks, {info['duplicates']} duplicate texts "
          f"dropped); dev {len(dev)}, test {len(test)}")
    if info["unknown_labels"]:
        print(f"WARNING labels not in the schema, ignored: {info['unknown_labels']}")
    if scope:
        print(f"Scored types: {labels}")
    print(support_table(dev, test, labels))

    extra = {p.stem: load_labels(p) for p in args.extra_schema}
    descs = (*DESCS, *extra)
    axes = [("desc", descs), ("names", NAMES), ("structure", STRUCTURES)]
    baseline = {"model": "v25", "desc": "full", "names": "snake", "structure": "single"}
    starts = [{**baseline, "model": m} for m in args.models] if args.models else [baseline]
    if not args.models:
        axes.append(("model", tuple(MODELS)))
    print(f"\nStart from {starts}, then one axis at a time: " + ", ".join(f"{a}={list(v)}" for a, v in axes))
    if args.dry_run:
        return 0

    runners: dict[str, Runner] = {}
    log = []
    trial_raw: dict[str, list] = {}
    skipped: set[str] = set()
    lang_idx = {lang: idx for lang in ("fr", "nl") if (idx := [i for i, s in enumerate(dev) if lang_of(s["text"]) == lang])}

    def trial(cfg: dict) -> float:
        name = "|".join(cfg.values())
        if name in skipped:
            return -1.0
        if name not in trial_raw:
            try:
                trial_raw[name] = run_config(cfg, dev, "dev", args.schema, args.post, extra, runners, scope)
            except FileNotFoundError:
                if not args.cache_only:
                    raise
                skipped.add(name)
                print(f"  {name:<44} not cached, skipped (--cache-only)", flush=True)
                return -1.0
            t, f1 = best_global(dev, trial_raw[name], labels)
            row = {"config": dict(cfg), "threshold": t, "dev_f1": f1}
            for lang, idx in lang_idx.items():
                row[f"dev_f1_{lang}"] = f1_at([dev[i] for i in idx], [trial_raw[name][i] for i in idx], labels,
                                              global_thresholds(labels, t))
            log.append(row)
            langs = "  ".join(f"{lang} {row[f'dev_f1_{lang}']:.3f}" for lang in lang_idx)
            print(f"  {name:<44} best global threshold {t:.1f}  dev F1 {f1:.3f}  ({langs})", flush=True)
        return next(r["dev_f1"] for r in log if r["config"] == cfg)

    winners: dict[str, dict] = {}  # model (or "best") -> {config, global_threshold, per_type_thresholds, dev_f1}
    for start in starts:
        best = dict(start)
        if args.cache_only:
            # No new runs: the best of every cached configuration of this model (the coordinate search would stop at
            # the first uncached step when the conventions change which value wins).
            print(f"\nAll cached configurations of {best['model']} on the dev set")
            grid = [dict(zip(("model", "desc", "names", "structure"), (best["model"], d, n, s)))
                    for d in descs for n in NAMES for s in STRUCTURES]
            cached = [c for c in grid if cache_path(c, "dev", args.schema, args.post, scope).exists()]
            scores = {"|".join(c.values()): trial(c) for c in cached}
            best = dict(zip(best, max(scores, key=scores.get).split("|")))
        else:
            print(f"\nSearch on the dev set, starting from {best}")
            trial(best)
            for axis, values in axes:
                scores = {v: trial({**best, axis: v}) for v in values}
                best[axis] = max(scores, key=scores.get)
                print(f"-> {axis}: {best[axis]}", flush=True)

        raw = trial_raw["|".join(best.values())]
        t_global, f1_global = best_global(dev, raw, labels)
        per_type = tune_per_type(dev, raw, labels, t_global)
        f1_per_type = f1_at(dev, raw, labels, per_type)
        print(f"\nBest config {best}\n  global threshold {t_global:.1f}: dev F1 {f1_global:.3f}; "
              f"per-type thresholds: dev F1 {f1_per_type:.3f} (tuned on dev, optimistic)")
        for lang, idx in lang_idx.items():
            part = [dev[i] for i in idx]
            print(f"  {lang}: {len(part)} dev texts, F1 {f1_at(part, [raw[i] for i in idx], labels, global_thresholds(labels, t_global)):.3f}")
        key = best["model"] if args.models else "best"
        winners[key] = {"config": best, "global_threshold": t_global, "per_type_thresholds": per_type, "dev_f1": f1_global}
        suffix = f"_{key}" if args.models else ""
        (args.out / f"errors_dev{suffix}.md").write_text(
            errors_report(dev, raw, global_thresholds(labels, t_global), labels), encoding="utf-8")

    overall = max(winners, key=lambda k: winners[k]["dev_f1"])
    best, t_global, per_type = (winners[overall][k] for k in ("config", "global_threshold", "per_type_thresholds"))
    if args.models:
        print(f"\nOverall best on dev: {overall} {best} (F1 {winners[overall]['dev_f1']:.3f})")
    (args.out / "best_config.json").write_text(json.dumps(
        {"config": best, "global_threshold": t_global, "per_type_thresholds": per_type, "types": labels,
         "conventions": conventions,
         "per_model": winners, "trials": log}, indent=1), encoding="utf-8")

    base_name = "|".join(baseline.values())
    t_base = best_global(dev, trial_raw[base_name], labels)[0]
    runs = {f"baseline (t {t_base:.1f})": (trial_raw[base_name], global_thresholds(labels, t_base))}
    for key, w in winners.items():
        runs[f"{key} best (t {w['global_threshold']:.1f})"] = (trial_raw["|".join(w["config"].values())],
                                                              global_thresholds(labels, w["global_threshold"]))
    table = per_type_table(dev, runs, labels)
    print("\nPer type, dev set\n" + table)
    (args.out / "per_type_dev.md").write_text(
        "# Per-type F1, dev set\n\n" + "\n".join(f"- {key}: `{w['config']}`" for key, w in winners.items())
        + f"\n\n{table}\n", encoding="utf-8")
    print(f"Wrote best_config.json, errors_dev*.md and per_type_dev.md to {args.out}")

    if args.check_export:
        check(args, labels, scope, baseline, t_base, winners, extra, runners)
    if args.final:
        final(args, dev, test, labels, best, t_global, per_type, extra, runners, scope)
    for runner in runners.values():
        runner.close()
    return 0


def check(args, labels, scope, baseline, t_base, winners, extra, runners) -> None:
    """ The baseline and the best config(s), with their dev thresholds, on all tasks of a second export. Nothing is
        tuned on it, so it shows whether the dev choice holds on other documents. """
    samples, info = load_gold(args.check_export, set(load_labels(args.schema)), set(labels), args.clean_gold, args.post.merge)
    split_name = "check_" + args.check_export.stem
    runs = {f"baseline (t {t_base:.1f})": (run_config(baseline, samples, split_name, args.schema, args.post, extra, runners, scope),
                                           global_thresholds(labels, t_base))}
    for key, w in winners.items():
        try:
            raw = run_config(w["config"], samples, split_name, args.schema, args.post, extra, runners, scope)
        except FileNotFoundError:
            if not args.cache_only:
                raise
            print(f"Check: {key} best {w['config']} not cached on {args.check_export.name}, left out (--cache-only)")
            continue
        runs[f"{key} best (t {w['global_threshold']:.1f})"] = (raw, global_thresholds(labels, w["global_threshold"]))
    table = per_type_table(samples, runs, labels)
    print(f"\nCheck on {args.check_export.name} ({len(samples)} samples, all tasks)\n{table}")
    (args.out / "per_type_check.md").write_text(
        f"# Per-type F1 on {args.check_export.name} ({len(samples)} samples), configs and thresholds chosen on dev\n\n"
        + "\n".join(f"- {key}: `{w['config']}`" for key, w in winners.items()) + f"\n\n{table}\n\n"
        "Caveat: the `fix_fr` descriptions contain examples taken from project-120 dev texts.\n", encoding="utf-8")


def final(args, dev, test, labels, best, t_global, per_type, extra, runners, scope=None) -> None:
    """ Baseline and best config on the test set, once. The baseline is the schema as it is at threshold 0.5. """
    base_cfg = {"model": "v25", "desc": "full", "names": "snake", "structure": "single"}
    runs = {
        "baseline": (run_config(base_cfg, test, "test", args.schema, args.post, extra, runners, scope), global_thresholds(labels, 0.5)),
        "best_global": (run_config(best, test, "test", args.schema, args.post, extra, runners, scope), global_thresholds(labels, t_global)),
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
