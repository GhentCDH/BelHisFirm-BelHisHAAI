""" Structuring of company deeds: one OCR JSON per deed (a published act of the Moniteur annexes) -> GLiNER entities
    (ner.py, the per-domain models of domains.json) -> rule-based linking (linker.py, merge.py) and the deed record
    (acts.py) -> per deed `<id>.ner.json` (the database record), `<id>.entities.json` (all evidence) and
    `<id>.actors.csv` (export.py). Quality per batch: qa.py; rule changes checked with regression.py. Entry point:
    cli.py. See README.md. """
