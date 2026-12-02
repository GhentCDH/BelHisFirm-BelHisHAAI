# Structuring of company deeds

OCR JSON per deed → GLiNER entities → rule-based linking → one database record per deed.

## Run a batch

```bash
uv run python -m src.processors.text_processor.structure.cli ocr data/ner/test_deeds \
    --out output/structured/company_deeds [--reuse-entities] [--labelstudio]
uv run python -m src.processors.text_processor.structure.qa data/ner/test_deeds --out output/structured/company_deeds
```

- **Input**: OCR JSON files, or folders searched recursively for `OCR.json` (`<record_id>-<slug>/OCR.json`) or
  `<id>_OCR.json`. The deed id is the `record.record_id` inside the JSON. Page headers / footers and unread elements
  (tables) are left out of the text; their warnings go to the record.
- **NER**: `ner.py` runs every domain of `domains.json` (adapter or zero-shot, the conventions as post-processing).
  `--reuse-entities` reads `<id>.entities.json` of an earlier run instead (no GPU).
- `--labelstudio` also writes `labelstudio_tasks.json` (entities and links, to correct by hand).

## Output per deed (`<out>/<id>/`)

| File | Content |
|---|---|
| `<id>.ner.json` | The database record, values only: `file`, `deed` (deed number, title, publication, act and secondary acts, form, date, place, notary, registration, deposit, meetings), `company` (role, name, legal form, object, term, seat, capital, securities), `actors` (incl. `contribution`), `cited_acts`, `annexes`, `warnings`. Dates `{text, iso}`, references to actors `{id, name}`, empty fields omitted. |
| `<id>.entities.json` | All evidence: every entity (GLiNER and rule) with offsets, confidence, layout element and `used_for` (actor and field, company field, deed, statutes, inventory, annex, review), the element boxes, sections, and the passages of the fields read by pattern. |
| `<id>.actors.csv` | One row per actor (the company first) with the deed keys `file_id, deed_number, deed_date, act_type, company`. |

Batch files: `qa.csv`, `qa_flags.md` (qa.py), `labelstudio_tasks.json`.

### Roles

party, founder, contributor, seat host / former seat host, liquidator, administrator, auditor, director, former administrator / auditor,
partner, retiring / incoming partner, subscriber, representative, grantor / mandatary, notary, witness, official,
signatory, relative, mentioned. The company row: founded / dissolved company (+ its roles when it acts in its own
deed). See the docstring of `export.py`.

## Modules

| Module | Role |
|---|---|
| `input.py` | OCR JSON → `Deed` (text, evidence per offset, header, deed number, publication, warnings) |
| `ner.py`, `domains.json` | GLiNER per domain |
| `linker.py` | sections (deed / annexes), parties and their attributes, roles, representation, relations |
| `merge.py` | one actor per person / firm (names, widows, generations, ambiguity) |
| `acts.py` | what the deed does: act, date, registration, deposit, meetings, securities, cited acts, annexes |
| `statutes.py` | the company's statute clauses by formula: object, term (duration, start, end), seat (address, at whose home, transfers), contributions (cash, in kind) |
| `export.py` | the three files per deed |
| `qa.py` | batch quality check (missing fields, implausible actors) |
| `regression.py` | re-links the test deeds and the gold tasks and compares metrics with a baseline |

## Changing a rule

Rules must be general (a textual formula, a convention), never deed-specific. After a change:

```bash
uv run python -m src.processors.text_processor.structure.regression          # differences vs the baseline
uv run python -m src.processors.text_processor.structure.regression --baseline   # accept the new state
```

Review every difference (test deeds and the project-45 gold tasks) before accepting it.
