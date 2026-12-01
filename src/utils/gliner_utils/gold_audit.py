""" How far can a Label Studio NER export be trusted as ground truth? Writes a markdown report with, per entity type:
    how many labels are untouched pre-annotations, how much the annotators changed the pre-annotation, agreement between
    annotators on tasks annotated more than once, span hygiene, and the most frequent disagreement patterns.

    uv run python -m src.utils.gliner_utils.gold_audit EXPORT [EXPORT ...] [--types person occupation ...]

    The gold of a task is its latest finished annotation (as in gliner_schema_eval). Agreement is pairwise F1 over all
    pairs of finished annotations of a task, on (type, normalised text) and on exact (type, start, end).
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from src.utils.gliner_utils.gliner_eval import norm
from src.utils.gliner_utils.gliner_schema_eval import lang_of

DEFAULT_OUT = Path("output/gold_audit")
EDGE = re.compile(r"^\s|\s$|[,;:]$")


def finished(task: dict) -> list[dict]:
    return [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]


def spans(result: list[dict], types: set[str] | None) -> list[tuple[str, int, int, str, str]]:
    """ (label, start, end, text, origin) of the label results, restricted to `types`. """
    out = []
    for r in result or []:
        if r.get("type") != "labels":
            continue
        v = r["value"]
        out += [(label, v["start"], v["end"], v.get("text", ""), r.get("origin", ""))
                for label in v.get("labels", []) if types is None or label in types]
    return out


def as_text(sp) -> set[tuple[str, str]]:
    return {(label, norm(text)) for label, _, _, text, _ in sp}


def as_span(sp) -> set[tuple[str, int, int]]:
    return {(label, start, end) for label, start, end, _, _ in sp}


class Agreement:
    """ Pairwise F1 per type: 2 * |A & B| / (|A| + |B|), summed over pairs. """

    def __init__(self) -> None:
        self.both, self.total = Counter(), Counter()

    def add(self, a: set, b: set) -> None:
        for label in {x[0] for x in a | b}:
            la, lb = {x for x in a if x[0] == label}, {x for x in b if x[0] == label}
            self.both[label] += 2 * len(la & lb)
            self.total[label] += len(la) + len(lb)

    def f1(self, label: str | None = None) -> float | None:
        both = sum(self.both.values()) if label is None else self.both[label]
        total = sum(self.total.values()) if label is None else self.total[label]
        return both / total if total else None


def fmt(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def disagreements(text: str, a, b) -> list[tuple[str, str, str]]:
    """ (label, kind, example) for every span of `a` that `b` does not have exactly: `boundary` (b has the same type on
        an overlapping span), `type` (b has the same span with another type), `other type overlap`, or `missing`. """
    out = []
    exact_b = as_span(b)
    for label, start, end, t, _ in a:
        if (label, start, end) in exact_b:
            continue
        over = [(l2, s2, e2) for l2, s2, e2, _, _ in b if s2 < end and start < e2]
        if any(l2 == label for l2, _, _ in over):
            l2, s2, e2 = next(x for x in over if x[0] == label)
            kind, example = "boundary", f"{text[start:end]!r} vs {text[s2:e2]!r}"
        elif any((s2, e2) == (start, end) for _, s2, e2 in over):
            kind, example = "type", f"{t!r}: {label} vs {next(l2 for l2, s2, e2 in over if (s2, e2) == (start, end))}"
        elif over:
            l2, s2, e2 = over[0]
            kind, example = "other type overlap", f"{t!r} ({label}) vs {text[s2:e2]!r} ({l2})"
        else:
            kind, example = "missing", repr(t)
        out.append((label, kind, example))
    return out


def audit(export: Path, types: set[str] | None) -> str:
    tasks = json.loads(export.read_text(encoding="utf-8"))
    anns = [a for t in tasks for a in finished(t)]
    texts = Counter(t["data"]["text"] for t in tasks if finished(t))
    gold_tasks = [t for t in tasks if finished(t)]
    multi = [t for t in gold_tasks if len(finished(t)) > 1]

    origin, counts = defaultdict(Counter), Counter()
    pre_vs_gold, iaa_text, iaa_span = Agreement(), Agreement(), Agreement()
    hygiene, overlaps, dis = defaultdict(Counter), Counter(), defaultdict(Counter)
    examples: dict[tuple[str, str], Counter] = defaultdict(Counter)
    per_annotator = defaultdict(lambda: {"anns": 0, "labels": 0, "unedited": 0, "agree": Agreement()})
    no_parent = 0

    for task in gold_tasks:
        text = task["data"]["text"]
        done = finished(task)
        gold = spans(done[-1]["result"], types)
        for label, start, end, t, org in gold:
            counts[label] += 1
            origin[label][org] += 1
            if text[start:end] != t:
                hygiene[label]["offset/text mismatch"] += 1
            if EDGE.search(t):
                hygiene[label]["edge space/punct"] += 1
        ordered = sorted(gold, key=lambda x: (x[1], -x[2]))
        for (l1, s1, e1, *_), (l2, s2, e2, *_) in combinations(ordered, 2):
            if s2 < e1:
                overlaps[tuple(sorted((l1, l2)))] += 1
        parent = done[-1].get("prediction")
        if isinstance(parent, dict) and parent.get("result") is not None:
            pre_vs_gold.add(as_text(spans(parent["result"], types)), as_text(gold))
        else:
            no_parent += 1
        for a in done:
            sp = spans(a["result"], types)
            pa = per_annotator[a.get("completed_by")]
            pa["anns"] += 1
            pa["labels"] += len(sp)
            pa["unedited"] += sum(1 for *_, org in sp if org == "prediction")
            p = a.get("prediction")
            if isinstance(p, dict) and p.get("result") is not None:
                pa["agree"].add(as_text(spans(p["result"], types)), as_text(sp))
        for a, b in combinations(done, 2):
            sa, sb = spans(a["result"], types), spans(b["result"], types)
            iaa_text.add(as_text(sa), as_text(sb))
            iaa_span.add(as_span(sa), as_span(sb))
            for x, y in ((sa, sb), (sb, sa)):
                for label, kind, example in disagreements(text, x, y):
                    dis[label][kind] += 1
                    examples[(label, kind)][example] += 1

    labels = sorted(counts, key=lambda l: -counts[l])
    langs = Counter(lang_of(t["data"]["text"]) for t in gold_tasks)
    lead = [a.get("lead_time") or 0 for a in anns]
    L = [f"# Gold audit: {export.name}\n",
         f"- tasks {len(tasks)}, with a finished annotation {len(gold_tasks)}, duplicate texts "
         f"{sum(n - 1 for n in texts.values())}, annotated more than once {len(multi)}",
         f"- annotations {len(anns)} by {len(per_annotator)} annotators, median time per annotation "
         f"{statistics.median(lead):.0f} s, languages (rough) {dict(langs)}",
         f"- types: {'all' if types is None else sorted(types)}; gold = latest finished annotation of a task"
         + (f"; {no_parent} gold annotations have no parent pre-annotation" if no_parent else ""),
         "\n## Per type\n",
         "pre→gold F1: agreement of the pre-annotation with the final gold (1.00 = annotators changed nothing). "
         "Agreement: pairwise F1 between annotators on the tasks annotated more than once.\n",
         "| type | gold labels | unedited pre-annotation | edited | manual | pre→gold F1 | agreement (text) | "
         "agreement (exact span) | edge space/punct | offset mismatch |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for label in labels + [None]:
        o = origin[label] if label else sum(origin.values(), Counter())
        n = counts[label] if label else sum(counts.values())
        h = hygiene[label] if label else sum(hygiene.values(), Counter())
        L.append(f"| {label or '**ALL**'} | {n} | {o['prediction'] / n:.0%} | {o['prediction-changed'] / n:.0%} | "
                 f"{o['manual'] / n:.0%} | {fmt(pre_vs_gold.f1(label))} | {fmt(iaa_text.f1(label))} | "
                 f"{fmt(iaa_span.f1(label))} | {h['edge space/punct']} | {h['offset/text mismatch']} |")

    L += ["\n## Per annotator\n", "| annotator | annotations | labels | unedited pre-annotation | pre→own F1 |",
          "|---|---|---|---|---|"]
    for user, pa in sorted(per_annotator.items(), key=lambda kv: -kv[1]["anns"]):
        L.append(f"| {user} | {pa['anns']} | {pa['labels']} | {pa['unedited'] / max(pa['labels'], 1):.0%} | "
                 f"{fmt(pa['agree'].f1())} |")

    L += ["\n## Overlapping spans in the gold (type pairs)\n"]
    L += [f"- {a} / {b}: {n}" for (a, b), n in overlaps.most_common(12)] or ["- none"]

    if multi:
        L += ["\n## Disagreements between annotators (spans one annotator has and another has not exactly)\n",
              "| type | boundary | type | other type overlap | missing |", "|---|---|---|---|---|"]
        for label in labels:
            d = dis[label]
            L.append(f"| {label} | {d['boundary']} | {d['type']} | {d['other type overlap']} | {d['missing']} |")
        for label in labels:
            for kind in ("boundary", "type", "other type overlap", "missing"):
                ex = examples[(label, kind)].most_common(6)
                if ex:
                    L.append(f"\n**{label}, {kind}**: " + "; ".join(f"{e} x{n}" for e, n in ex))
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a Label Studio NER export as ground truth.")
    parser.add_argument("exports", type=Path, nargs="+")
    parser.add_argument("--types", nargs="+", default=None, help="Only these entity types")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    for export in args.exports:
        report = audit(export, set(args.types) if args.types else None)
        suffix = ("_" + "-".join(sorted(args.types)) if len(args.types) <= 6 else f"_{len(args.types)}types") \
            if args.types else ""
        path = args.out / f"{export.stem}{suffix}.md"
        path.write_text(report, encoding="utf-8")
        print(report)
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
