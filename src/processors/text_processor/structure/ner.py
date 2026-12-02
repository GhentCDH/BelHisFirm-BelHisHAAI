""" NER for the structuring pipeline: every domain of domains.json with its adapter (or zero-shot), then the
    conventions as post-processing (gliner_schema_eval.Post) and the derived securities types. A model is loaded once
    for all domains that use it. """

import json
from collections import defaultdict
from pathlib import Path

from src.processors.text_processor.entity_extractor import SCHEMA_PATH
from src.utils.gliner_utils.blocks import load_labels
from src.utils.gliner_utils.conventions import derive_securities
from src.utils.gliner_utils.gliner_schema_eval import MODELS, Post, Runner, entity_specs, passes_of

VARIANTS = Path("src/processors/text_processor/schema_variants")
CONFIG = Path(__file__).with_name("domains.json")


def load_config(path: Path = CONFIG) -> dict:
    return {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def run(texts: list[str], config: dict, schema: Path = SCHEMA_PATH) -> list[list[dict]]:
    """ The entities of every text (label, text, start, end, confidence, and derived fields for securities). """
    extra = {p.stem: load_labels(p) for p in VARIANTS.rglob("*.json")}
    groups = defaultdict(list)
    for name, conf in config.items():
        groups[(conf["model"], conf.get("adapter"))].append(conf)
    out: list[list[dict]] = [[] for _ in texts]
    for (model, adapter), confs in groups.items():
        runner = Runner(MODELS[model], Path(adapter) if adapter else None)
        for conf in confs:
            scope = set(conf["types"])
            specs = entity_specs(schema, conf["desc"], conf["names"], extra)
            raw = runner.extract(texts, specs, passes_of("scope", schema, scope))
            post = Post(cache=Path("."), strip_titles=True, rules=True).apply(raw, scope, texts)
            for i, entities in enumerate(post):
                out[i] += [e for e in entities if e["confidence"] >= conf.get("threshold", 0.5)]
        runner.close()
    return [derive_securities(sorted(e, key=lambda x: (x["start"], -x["end"])), t) for e, t in zip(out, texts)]
