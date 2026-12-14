# Structuring of company deeds

OCR JSON per deed → GLiNER entities → rule-based linking → one database record per deed.

## Run a batch

```bash
uv run python -m src.processors.text_processor.structure.cli ocr data/ner/test_deeds \
    --out output/structured/company_deeds [--reuse-entities] [--labelstudio]
uv run python -m src.processors.text_processor.structure.qa data/ner/test_deeds --out output/structured/company_deeds
```

- **Input**: OCR JSON files, or folders searched recursively for `OCR.json` (`<YEAR>_<record_id>_<slug>/OCR.json`),
  `<id>_OCR.json` or `ocr_data.json` (the block format: `ocr_data.json` + `record_meta.json` per deed folder, one
  volume folder per Moniteur volume; `TITLE_PAGES` folders are skipped). For the block format, page numbers and the
  publication date a deed's own pages lack are taken from the page headers of the neighbouring deed folders, and the
  deed number in the act header wins over `record_meta.json` (with a warning). The deed id is the `record_id`. The Moniteur publication year comes from
  the file or folder name, which always starts with `YEAR_` (`1880_241_…`); without it, the year of the page header,
  with a warning. Deed numbers restart every year: `deed_key` (`1880-343`) is the unique key.
- **Errata**: `--corrections corrections.csv` (columns `year, printed_number, number`) corrects deed numbers printed
  wrongly in the Moniteur (the correction is only in the table of contents, not in the deed itself). Page headers / footers and unread elements
  (tables) are left out of the text; their warnings go to the record.
- **Languages**: French and Dutch deeds (`Verschenen`, `notaris ter standplaats van`, `wonende te`, `getuigen`,
  `Geregistreerd`, `neergelegd ter griffie`, Dutch dates in words and Dutch legal forms); the NER is the same.
- **Private acts and extracts** have no notary formula: their date is the act they reproduce (`Par acte sous seing
  privé en date du …`), the date they open with, or a signed `<Place>, le <date>.` line; their parties come from
  `Entre les soussignés`, `entre M. X et M. Y`, or the subjects of `ont déclaré avoir constitué`.
- **NER**: `ner.py` runs every domain of `domains.json` (adapter or zero-shot, the conventions as post-processing).
  `--reuse-entities` reads `<id>.entities.json` of an earlier run instead (no GPU).
- `--labelstudio` also writes `labelstudio_tasks.json` (entities and links, to correct by hand).

## Output per deed (`<out>/<id>/`)

| File | Content |
|---|---|
| `<id>.ner.json` | The database record, values only: `file`, `deed` (deed number, year, deed key, title, publication, event (what the deed does: type and secondary), form, document, date, place, notary, registration, deposit, meetings), `company` (legal form, name, seat, object, term, capital, shares, financial year end, general meeting, profit distribution, voting rights, acts), `actors` (occupation, domicile / residence / seat, address, contribution, positions in companies, relatives, representation, acts of firms), `cited_acts`, `annexes`, `warnings`. Dates `{text, iso}`, references to actors `{id, name}`, empty fields omitted. The fields are described in the docstring of `export.py`. |
| `<id>.entities.json` | All evidence: every entity (GLiNER and rule) with offsets, confidence, layout element and `used_for` (actor and field, company field, deed, statutes, inventory, annex, review), the element boxes, sections, and the passages of the fields read by pattern. |
| `<id>.actors.csv` | One row per actor (the company first) with the deed keys `file_id, deed_number, deed_date, event, company`. |

Batch files: `qa.csv`, `qa_flags.md` (qa.py), `labelstudio_tasks.json`.

### Roles and positions

- `roles`: the part an actor plays in the deed: party, founder, contributor, subscriber, representative,
  grantor / mandatary, notary, witness, official, signatory, seat host / former seat host, meeting chair /
  meeting secretary / scrutineer (the officers of a meeting the minutes record), relative, mentioned. `notary` is
  only a notary of the deed itself (its opening formula `par-devant Me X et Me Y`, `le notaire X, soussigné`, its
  signature) or of an annexed act; the notary of a cited act (`constituée par acte avenu devant Me Biar`) is
  `mentioned`, with the occupation notaire, and is not flagged by QA. Receveurs are left out. A shared plural
  occupation goes to each person in the singular (`tous deux négociants` -> `négociant`, `fabriekanten` -> `fabriekant`; `et` / `en` splits two).
- `positions_in`: functions in a company, `{position, organisation, change}`. `change` is `appointed`, `left` or
  `in office`, so a board can be reconstructed over time. Positions: administrator, auditor (commissaire), director,
  manager (gérant / directeur-gérant), managing director, chairman, liquidator, partner, limited partner,
  accountant, … The organisation is the deed's company (`{id: company}`) or a firm among the actors.
- The company: no role of its own (what the deed does to it is `deed.event`); `roles` only when it acts in its own
  deed.

### Places

The NER label stays `city`; the linker types it by the words before it: a person's `domicile` (demeurant,
domicilié), a notary's `residence` (résidant à; a notary without a cue), a firm's `seat` (siège, établie à). The
street address (as `street` and `house_number`), arrondissement, province and country written after the city are
added by formula.

## Modules

| Module | Role |
|---|---|
| `input.py` | OCR JSON → `Deed` (text, evidence per offset, header, deed number, publication, warnings) |
| `ner.py`, `domains.json` | GLiNER per domain |
| `linker.py` | sections (deed / annexes), parties and their attributes, roles, representation, relations |
| `merge.py` | one actor per person / firm (names, widows, generations, ambiguity) |
| `acts.py` | what the deed does: act, date, registration, deposit, meetings, securities, cited acts, annexes |
| `statutes.py` | the company's statute clauses by formula: object, term (duration, start, end), seat (address, region, at whose home, transfers), contributions (cash, in kind), financial year end, general meeting, profit distribution, voting rights |
| `export.py` | the three files per deed |
| `qa.py` | batch quality check (missing fields, implausible actors) |
| `regression.py` | re-links the test deeds and the gold tasks and compares metrics with a baseline |

## Changing a rule

Rules must be general (a textual formula, a convention), never deed-specific. After a change:

```bash
uv run python -m src.processors.text_processor.structure.regression          # differences vs the baseline
uv run python -m src.processors.text_processor.structure.regression --baseline   # accept the new state
```

Review every difference (test deeds and the project-45 gold tasks) before accepting it. For a new field, also run
`cli gold` on the project-45 and project-120 exports and read every value it finds (false positives).
