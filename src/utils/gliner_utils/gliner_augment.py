""" Augments GLiNER training chunks (train.json of gliner_trainset) by entity substitution: in a copy of a chunk every
    person name, title, occupation and position is replaced by another one of the same type seen in the same training
    file (titles and roles keep their number: `MM.` only by a plural title, `administrateurs` by a plural role). The
    context stays real text; only the entities change, which teaches the model the context rather than the names.

    uv run python -m src.utils.gliner_utils.gliner_augment datasets/gliner/cv_person/fold0/gold/train.json \\
        --out datasets/gliner/cv_person/fold0/aug/train.json [--variants 1] [--upper 0.2]

    The pools come from the input file only, so in a cross-validation fold no held-out text leaks in. A chunk whose
    mention is labelled with two types is copied unchanged (not varied).
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.utils.gliner_utils.conventions import TITLE_WORD
from src.utils.gliner_utils.gliner_schema_eval import lang_of

PLURAL_TITLES = {"mm.", "mm", "messieurs", "mesdames", "sieurs", "heeren"}
NOBLE_TITLES = {"baron", "baronne", "comte", "comtesse", "vicomte", "chevalier", "marquis", "duc", "prince", "jhr",
                "jonkheer", "écuyer"}


def kind(label: str, mention: str, lang: str) -> tuple[str, str, str]:
    """ The pool a mention is swapped within: its type, the number (roles, titles) or rank (noble titles), and the
        language of its text (a Dutch role is not put into a French text). """
    low = mention.lower()
    if label == "honorific_title":
        return label, "plural" if low in PLURAL_TITLES else "noble" if low in NOBLE_TITLES else "singular", lang
    if label in ("occupation", "corporate_position"):
        return label, "plural" if re.search(r"[sx]$", low.split()[0]) else "singular", lang
    return label, "", lang


def poolable(label: str, mention: str, count: int) -> bool:
    """ Whether a mention may be put into other texts: names always; titles only real titles; titles and roles only
        when annotated at least twice, which keeps one-off annotation errors out. """
    if label == "person":
        return True
    if label == "honorific_title" and not TITLE_WORD.match(mention):
        return False
    return count >= 2


def variant(sample: dict, pools: dict, rng: random.Random, upper: float) -> dict | None:
    lang = lang_of(sample["text"])
    owner: dict[str, str] = {}
    for label, mentions in sample["entities"].items():
        for m in mentions:
            if owner.setdefault(m, label) != label:
                return None  # the same text under two types: no clean substitution
    if not owner:
        return None
    mapping = {}
    for mention, label in owner.items():
        pool = [p for p in pools[kind(label, mention, lang)] if p != mention]
        if not pool:
            continue
        new = rng.choice(pool)
        if label == "person" and (mention.isupper() or rng.random() < upper):
            new = new.upper()
        mapping[mention] = new
    if not mapping:
        return None
    pattern = re.compile("|".join(r"(?<![\w-])" + re.escape(m) + r"(?![\w-])"
                                  for m in sorted(mapping, key=len, reverse=True)))
    text = pattern.sub(lambda match: mapping[match.group(0)], sample["text"])
    entities = {label: [] for label in sample["entities"]}
    for mention, label in owner.items():
        new = mapping.get(mention, mention)
        if new in text and new not in entities[label]:
            entities[label].append(new)
    return {**sample, "text": text, "entities": entities, "augmented": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entity-substitution augmentation of GLiNER training chunks.")
    parser.add_argument("train", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Output train.json: the input plus the variants")
    parser.add_argument("--variants", type=int, default=1, help="Variants per chunk that has entities")
    parser.add_argument("--upper", type=float, default=0.2, help="Chance a swapped name is written in capitals")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    samples = json.loads(args.train.read_text(encoding="utf-8"))
    counts = Counter((label, m, lang_of(s["text"])) for s in samples for label, ms in s["entities"].items() for m in ms)
    pools: dict[tuple, list[str]] = defaultdict(list)
    for (label, m, lang), n in sorted(counts.items()):
        if poolable(label, m, n) and m not in pools[kind(label, m, lang)]:
            pools[kind(label, m, lang)].append(m)
    rng = random.Random(args.seed)
    extra = [v for s in samples if any(s["entities"].values()) for _ in range(args.variants)
             if (v := variant(s, pools, rng, args.upper))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(samples + extra, ensure_ascii=False, indent=1), encoding="utf-8")
    missing = sum(m not in v["text"] for v in extra for ms in v["entities"].values() for m in ms)
    print(f"{len(samples)} chunks + {len(extra)} variants -> {args.out}; pools: "
          + ", ".join(f"{k[0]}/{k[1] or '-'}/{k[2]} {len(v)}" for k, v in sorted(pools.items()))
          + f"; mentions not found in their variant: {missing}")
    for v in extra[:3]:
        print("  e.g.", v["text"][:160].replace("\n", " "), "|", {k: m[:3] for k, m in v["entities"].items() if m})
    return 0


if __name__ == "__main__":
    sys.exit(main())
