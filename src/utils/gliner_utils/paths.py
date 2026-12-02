""" Where the NER data, models and outputs live (one place, so modules and docs agree).

    data/ner/
      gold/raw/project<N>_<export date>.json   Label Studio exports as delivered (never edited)
      gold/clean/project<N>.json                the same after clean_export (conventions + reviewed additions)
      gold/reviewed_additions.json              reviewed missing annotations (clean_export --additions)
      unlabelled/pages_<date>/                  page folders without annotation (silver labels)
      test_deeds/<record_id>-<slug>/OCR.json    company deeds for the structuring pipeline
    src/processors/text_processor/schema_variants/descriptions/<domain>.json   entity descriptions per domain
    model/gliner/adapters/<base>-<domain>-<data>/   production adapters;  cv_<domain>/fold<i>/<config>/   CV adapters
    output/logs/  output/cv_<domain>/  output/structured/<batch>/<id>/<id>.{ner,entities}.json, <id>.actors.csv

    LEGACY maps the earlier file names (Label Studio hash names) to the current ones, so CV manifests and caches
    written before the renaming still match their sources.
"""

from pathlib import Path

DATA = Path("data/ner")
GOLD_RAW = {"project45": DATA / "gold/raw/project45_2026-11-30.json",
            "project120": DATA / "gold/raw/project120_2026-11-30.json"}
GOLD_CLEAN = {"project45": DATA / "gold/clean/project45.json", "project120": DATA / "gold/clean/project120.json"}
ADDITIONS = DATA / "gold/reviewed_additions.json"
UNLABELLED = DATA / "unlabelled/pages_2026-11-30"
TEST_DEEDS = DATA / "test_deeds"

DESCRIPTIONS = Path("src/processors/text_processor/schema_variants/descriptions")
ADAPTERS = Path("model/gliner/adapters")
PERSON_ADAPTER = {"v2": ADAPTERS / "gliner2-person-gold", "v25": ADAPTERS / "gliner25-person-gold"}
LOGS = Path("output/logs")
STRUCTURED = Path("output/structured")

LEGACY = {"project-45-at-2026-11-30-14-42-11c79f2d.json": GOLD_RAW["project45"].name,
          "project-120-at-2026-11-30-13-35-72c5955f.json": GOLD_RAW["project120"].name,
          "project-45-at-2026-11-30-14-42-11c79f2d.clean.json": GOLD_CLEAN["project45"].name,
          "project-120-at-2026-11-30-13-35-72c5955f.clean.json": GOLD_CLEAN["project120"].name,
          "person_conv": "person", "location_conv": "location", "org_conv": "organisation", "legal_conv": "legal",
          "date_conv": "date", "securities_conv": "securities"}


def same_file(a: str | Path, b: str | Path) -> bool:
    """ Whether two paths name the same data file, also across the renaming (LEGACY). """
    name = lambda p: LEGACY.get(Path(p).name, Path(p).name)
    return name(a) == name(b)
