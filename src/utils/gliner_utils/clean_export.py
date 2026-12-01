""" Writes a copy of a Label Studio NER export with the annotation conventions (conventions.py) applied, for re-import
    into Label Studio and for scoring. Every annotation of a task is cleaned, so agreement can be measured again.

    Fixes, in this order, per annotation:
      whitespace   spans lose leading and trailing whitespace (all types)
      article      occupations and positions lose their article (`le receveur` -> `receveur`)
      period       an `M` / `MM` / `Mr` honorific is extended over the `.` that follows it; a `.`-only honorific is
                   dropped (merged into the honorific before it, or a stray label)
      title        a person span starting with a title is split: the person loses it, an honorific_title is added
      relabel      a person-type span whose head word is in the LEXICON gets the lexicon type
      added        an occurrence of a lexicon word that no span covers gets a new span (origin "manual")
    Spans whose offsets and text already disagree are left alone; they go to a review list together with the honorific
    labels that look like names or initials and the combined ones (`M. le baron`), which need a human.

    uv run python -m src.utils.gliner_utils.clean_export EXPORT [--out PATH] [--review PATH]
"""

import argparse
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from src.utils.gliner_utils.conventions import (LEXICON, LEXICON_WORD, PERSON_TYPES, TITLE, lexicon_type,
                                                strip_article)

DEFAULT_REVIEW_DIR = Path("output/gold_audit")
SHORT_TITLES = {"m", "mm", "mr"}
KNOWN_TITLES = re.compile(r"^(?:m|mm|mme|mlle|me|dr|mr|mrs|messieurs|monsieur|madame|mesdames|mademoiselle|veuve|vve|"
                          r"épouse|dame|sieur|sieurs|heer|heeren|mevrouw|weduwe|baron|baronne|chevalier|comte|"
                          r"comtesse|vicomte|marquis|duc|prince|jhr|jonkheer|docteur|maître|abbé|révérend)\.?$",
                          re.IGNORECASE)


def label_of(r: dict) -> str:
    return (r["value"].get("labels") or [""])[0]


def consistent(r: dict, text: str) -> bool:
    v = r["value"]
    return text[v["start"]:v["end"]] == v.get("text", "").replace("\\n", "\n")


def set_span(r: dict, text: str, start: int, end: int) -> None:
    r["value"]["start"], r["value"]["end"], r["value"]["text"] = start, end, text[start:end]


def new_result(template: dict | None, text: str, start: int, end: int, label: str) -> dict:
    return {"id": uuid.uuid4().hex[:10], "type": "labels", "origin": "manual",
            "from_name": (template or {}).get("from_name", "label"), "to_name": (template or {}).get("to_name", "text"),
            "value": {"start": start, "end": end, "text": text[start:end], "labels": [label]}}


def clean_annotation(annotation: dict, text: str, stats: Counter, examples: dict) -> None:
    results = annotation.get("result", [])
    labels = [r for r in results if r.get("type") == "labels" and consistent(r, text)]
    referenced = {r.get(k) for r in results if r.get("type") == "relation" for k in ("from_id", "to_id")}
    template = labels[0] if labels else None
    drop: set[int] = set()
    added: list[dict] = []

    def note(kind: str, label: str, before: str, after: str) -> None:
        stats[(kind, label)] += 1
        if len(examples[(kind, label)]) < 4:
            examples[(kind, label)].append(f"{before!r} -> {after!r}")

    # whitespace and article
    for r in labels:
        v, label = r["value"], label_of(r)
        before = v["text"]
        span = text[v["start"]:v["end"]]
        if not span.strip():
            continue
        start, end = v["start"] + len(span) - len(span.lstrip()), v["end"] - (len(span) - len(span.rstrip()))
        if (start, end) != (v["start"], v["end"]):
            set_span(r, text, start, end)
            stats[("whitespace", label)] += 1
        stripped, new_start = strip_article(label, text[start:end], start)
        if new_start != start:
            set_span(r, text, new_start, end)
            note("article", label, before, r["value"]["text"])

    # honorific period
    honorifics = sorted((r for r in labels if label_of(r) == "honorific_title"), key=lambda r: r["value"]["start"])
    for r in honorifics:
        v = r["value"]
        if id(r) in drop:
            continue
        if v["text"].lower() in SHORT_TITLES and text[v["end"]:v["end"] + 1] == ".":
            dot = next((o for o in honorifics if o["value"]["start"] == v["end"] and o["value"]["text"] == "."), None)
            if dot is not None and dot.get("id") not in referenced:
                drop.add(id(dot))
                stats[("period: '.' span merged", "honorific_title")] += 1
            set_span(r, text, v["start"], v["end"] + 1)
            note("period", "honorific_title", v["text"][:-1], v["text"])
    for r in honorifics:
        if id(r) not in drop and r["value"]["text"].strip(" .") == "" and r.get("id") not in referenced:
            drop.add(id(r))
            stats[("period: stray '.' dropped", "honorific_title")] += 1

    # title inside a person span
    covered = [(r["value"]["start"], r["value"]["end"]) for r in honorifics if id(r) not in drop]
    for r in labels:
        if label_of(r) != "person":
            continue
        v = r["value"]
        match = TITLE.match(v["text"])
        rest = v["text"][match.end():].strip() if match else ""
        if not match or not rest or KNOWN_TITLES.match(rest):  # `M. M.`: no name left, for the review list
            continue
        title_start, title_end, before = v["start"], v["start"] + len(match.group(0).rstrip()), v["text"]
        set_span(r, text, v["start"] + match.end(), v["end"])
        note("title split off the person", "person", before, r["value"]["text"])
        if not any(s < title_end and title_start < e for s, e in covered):
            added.append(new_result(template, text, title_start, title_end, "honorific_title"))
            stats[("title added as honorific", "honorific_title")] += 1

    # relabel by lexicon
    for r in labels:
        label = label_of(r)
        if label not in PERSON_TYPES or label in ("person", "honorific_title"):
            continue
        target = lexicon_type(r["value"]["text"])
        if target and target != label:
            r["value"]["labels"] = [target]
            note(f"relabel {label} -> {target}", target, r["value"]["text"], target)

    # lexicon words nobody labelled
    spans = [(r["value"]["start"], r["value"]["end"]) for r in labels if id(r) not in drop]
    spans += [(a["value"]["start"], a["value"]["end"]) for a in added]
    broken = [(r["value"]["start"], r["value"]["end"]) for r in results
              if r.get("type") == "labels" and not consistent(r, text)]
    for match in LEXICON_WORD.finditer(text):
        s, e = match.span()
        if any(a < e and s < b for a, b in spans + broken):
            continue
        target = LEXICON[match.group(1).lower()]
        added.append(new_result(template, text, s, e, target))
        note("added", target, text[max(0, s - 25):s].replace("\n", " ") + "[", match.group(0) + "]")

    annotation["result"] = [r for r in results if id(r) not in drop] + added
    if "result_count" in annotation:
        annotation["result_count"] = len(annotation["result"])


def review(tasks: list[dict]) -> str:
    """ Markdown list of what a human should look at in Label Studio (latest annotation of every task). """
    lines = ["# Spans to review by hand\n", "| task | label | span | context |", "|---|---|---|---|"]
    for task in tasks:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        if not done:
            continue
        text = task["data"]["text"]
        for r in done[-1]["result"]:
            if r.get("type") != "labels":
                continue
            v, label = r["value"], label_of(r)
            reason = None
            if not consistent(r, text):
                reason = "offsets and text disagree"
            elif label == "honorific_title" and not KNOWN_TITLES.match(v["text"].strip()):
                reason = "combined title" if " " in v["text"].strip() else "not a known title (name or initial?)"
            elif label == "person" and (KNOWN_TITLES.match(v["text"].strip()) or TITLE.match(v["text"])):
                reason = "person span that is or starts with a title"
            if reason:
                s, e = v["start"], v["end"]
                context = (text[max(0, s - 30):s] + "[" + text[s:e][:60] + "]" + text[e:e + 30]).replace("\n", " ")
                lines.append(f"| {task['id']} | {label}: {reason} | {v.get('text', '')[:40]!r} | {context.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the annotation conventions to a Label Studio NER export.")
    parser.add_argument("export", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--review", type=Path, default=None)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = args.out or args.export.with_name(args.export.stem + ".clean.json")
    review_path = args.review or DEFAULT_REVIEW_DIR / f"{args.export.stem}_review.md"

    tasks = json.loads(args.export.read_text(encoding="utf-8"))
    stats, examples = Counter(), defaultdict(list)
    for task in tasks:
        for annotation in task.get("annotations", []):
            if not annotation.get("was_cancelled"):
                clean_annotation(annotation, task["data"]["text"], stats, examples)
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(review(tasks), encoding="utf-8")

    print(f"Changes (all annotations), written to {out}")
    for (kind, label), n in sorted(stats.items()):
        ex = "; ".join(examples.get((kind, label), [])[:3])
        print(f"  {kind:<34}{label:<20}{n:>5}   {ex}")
    print(f"Review list: {review_path} ({review(tasks).count(chr(10)) - 3} spans)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
