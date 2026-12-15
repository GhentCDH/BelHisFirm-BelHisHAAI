# GLiNER NER and deed structuring: notes

## Current state (2026-12-14) — read this first; the sections below are the history, in order

**Data and names** (one paths module: `src/utils/gliner_utils/paths.py`; its `LEGACY` map links the older names
used in the history below — `experiments/project-45-at-…`, `*_conv.json`, `v2_person`, `<id>_NER.json` — to these)
```
data/ner/gold/raw/project{45,120}_2026-11-30.json   Label Studio exports as delivered
data/ner/gold/clean/project{45,120}.json            after clean_export (conventions + reviewed additions)
data/ner/gold/reviewed_additions.json               accepted gold_suggest additions
data/ner/unlabelled/pages_2026-11-30/               silver-label source
data/ner/test_deeds/1880_<record_id>_<slug>/OCR.json  7 company deeds (94 106 189 241 243 577 608); YEAR_ as in production
schema_variants/descriptions/<domain>.json          descriptions per domain (fix_fr / fix_bilingual: zero-shot variants)
model/gliner/adapters/gliner2-person-gold/          production person adapter (gliner25-person-gold: GLiNER2.5)
model/gliner/adapters/cv_<domain>/fold<i>/<config>/ CV adapters; scores in output/cv_<domain>/summary.md
output/structured/<batch>/<id>/<id>.ner.json, <id>.entities.json, <id>.actors.csv;  qa.csv, qa_flags.md
output/logs/ (all logs, cv_blocks.log), output/archive/ (finished experiment outputs)
```

**CV status** (3 folds, held-out project-45 dev tasks, micro F1 ALL; best epoch by validation F1 from organisation on)

| domain | zero-shot v2 | best adapter | status |
|---|---|---|---|
| person | 0.875 | v2_gold 0.912 | done |
| location | 0.949 | v2_both 0.961 | done |
| organisation | 0.785 | v25_gold 0.837 (v2_both 0.836) | done |
| legal | 0.627 | v2_gold 0.690 (v2_silver 0.690) | done |
| date | 0.769 | v2_both 0.889 (v2_silver 0.887, v2_gold 0.886) | done |
| securities | 0.687 (folds 0–1) | v25_gold 0.782, v2_silver 0.771 (folds 0–1) | fold 2 to run |

GPU only in windows the user approves; one block per fold:
`setsid nohup src/utils/gliner_utils/run_cv_block.sh <domain> <fold> >/dev/null 2>&1 &`.

**Structuring pipeline**: `src/processors/text_processor/structure/README.md` (run a batch, output files, roles,
QA, regression). Rules general only (production: 1M+ deeds); every rule change goes through `regression.py`.
Record format v6 (2026-12-14, after the domain expert's review `NER_actoren_evaluatie.pdf`): deed year / deed_key /
form + document, company clauses (financial year end, general meeting, profit distribution, voting rights, acts),
actors with full occupation, domicile / residence / seat, legal form and acts of firms, roles vs positions_in with
change (appointed / left / in office). Field list: docstring of `structure/export.py`.
New-texts batch (2026-12-14): `/mnt/ghentcdh_belhisfirm/Vincent - Nieuwe Teksten` (block format `ocr_data.json`,
80 deeds, 1880); 10 run to `output/structured/nieuwe_teksten/`. Rules added for private acts and extracts (parties,
date, event), shared attributes (`tous deux`), positions in minutes (appointed / left / in office, signers by
function), title-derived name / seat / object and former names, two seats, term `du … au …`, `L'apport de X
consiste …`, `se portant fort de`, and Dutch deeds. Data issues reported to the user: `000-TITLE_PAGES` holds deeds
1–99 unsplit; 004 has a cropped right column; meta deed numbers wrong in 004/006 (both 105), 012, 038, 078.
A second 10 (016 020 022 029 035 046 063 064 071 073) to `output/structured/nieuwe_teksten_2/`. Rules added:
deed dates of extracts (Dutch dates, weekday, `19'en`), parties (`Les soussignés :`, numbered lists without
`ont comparu`, surname first), shared attributes (`Tous trois`, `alle vier`, `demeurant ensemble`), kinship
(spouse, widower, Dutch), positions (active `a nommé`, `als bestuurder`, `continueront à gérer`), events (Dutch
constitution, discharge / liquidation closed, partner withdrawal; no balance sheets: tables go to another
pipeline), witnesses after the names, notary role only for the deed's own notaries, clauses (object stop,
Dutch object lists, more term formulas, legal form from the body), Dutch receveurs dropped. Upstream issue: in
`ocr_data.json` `spanning` blocks come before the `right` blocks above them (21 pages in 000, 001, 003, 048,
054, 064, 077, 079); the loader keeps the given order. Fixed after: 073 `Epouse PERIN-THIRY` (her signature), 020 Massart
(alias, appointment), the firm De Mélotte, de Noidans et Cie and its representatives, 022 arbitrators (`document: award`).
A third 10 (013 019 023 027 043 049 055 060 066 070) to `output/structured/nieuwe_teksten_3/`. Rules added:
balance sheets marked (`document: balance sheet`, not read: 013, 023), OCR forms of `et Cie` (`Cle`, `C ne`,
`C. 16`), rename of the firm (`La raison sociale X est remplacée par celle de : Y`), constitution / modification /
prorogation formulas (`continuée et renouvelée pour un terme`, `voulant modifier leur contrat`), `D'un acte reçu
par Me X` (extract), inline party lists (`entre MM. A, B et Mme C`), wives as `épouse X` / `Epse`, positions from a
clause (`a seul la signature sociale`, `cesse d'être gérant`, `il est remplacé … par`, `associé indéfiniment
responsable`, `commanditaire`), `Le but de la société est`, receveurs also as `Le receveur, Nols` and `perçu par M.
le receveur Hancart`. Then: given names across languages (`CARL. SIEGER` = `Charles Sieger`, 043), signature
lines without `(Signé)` and with a function (`Le nouveau gérant: EMILE RICHARD`, 066), `lui est adjoint … comme
directeur` / `en sa qualité de`, the subject of `sont convenus de ce qui suit` as party (066), cited contracts by
subject with their parties (`par les cessionnaires, MM. …`, 049) and the event `renunciation`. Open: 049's company
name `sucrerie` (a deed about shares, no company deed).
A fourth 10 (017 024 026 030 044 053 061 068 074 075) to `output/structured/nieuwe_teksten_4/` (QA flags 34 -> 5).
Rules added: parties of `Ont constitué entre eux une société` (paragraph break before the verb), `Le soussignés :`,
`et 3° M. X`, `Il résulte d'un acte … que : D'une part M. A …, et D'autre part : 1° …`; shared attributes (`Tous
industriels`, lists split by `;`, `Tous trois demeurant à X.` after a full stop); the declared firm (`La firme
sociale sera : A. Coucke et F. Cremmery`) as one name; an initial for a later given name (`J. Charles` =
`Sébastien-Joseph Charles`); dates of `acte sous seing privé passé à X en date du …`, the OCR's `Il résultat` /
`nolaire` in an extract opening, `en vertu d'un contrat reçu par Me X` as a cited act; positions (`seul commandité`,
`à titre d'associé en nom collectif`, `ces trois derniers simples associés commanditaires`, `gérant responsable de
la Société … X` for the deed's own company); `Mme Hubert Martin, née Gabrielle Latour` (wife, married name, her list
roles) and heirs (`laissant pour seuls héritiers`); the object stops at `, suivant acte passé devant …`. Found on the
way: `(signé)` in lower case was never read as a signature (about 100 more signatories on the gold, all checked);
the receveur after `Le receveur, (signé) X` is no longer added as a person (it merged with `Sophie Lamberty`, 11514).
Open: 061 has no event (the settlement of a manager's account; no act type fits); 017's object is missing in the
source (`ayant pour la fabrication`); `agissant … comme mandataire de : 2° M. X …` (a list after the colon) gives no
representation; positions from a clause go to the deed's company also when the person is named in another firm of
the deed (11612 Georges Bosson, partner of G. Bosson et Cie).

**Open items**: securities CV fold 2; swap the CV winners into `structure/domains.json`; LoRA for
the domains where an adapter beats zero-shot clearly; review spans of the gold (project-45).

**NER todo: misses that rules now cover (2026-12-15, new-texts batch 2).** These would be better found by the
model; each is patched by a rule in `structure/linker.py` for now. Annotate them consistently in the gold, then
retrain the person / organisation adapters:
- Back-references not tagged as person: `3° M. Jean, dit Joseph Massart, susnommé` in an appointment list, and
  the surnames in `MM. De Mélotte, Massart et Lhoist, susnommés` (020). Rule: SAID_PERSON / SAID_SURNAMES (only
  surnames already tagged elsewhere). Tag every mention of a person, also short back-references.
- Firms of several partners tagged as one person: `MM. De Mélotte, de Noidans et Cie` -> person `De Mélotte`
  (020). Rule: FIRM_TAIL with partners before `et Cie`. Tag the whole firm name as organization_name.
- Signatures under the husband's name (`Epouse PERIN-THIRY`, 073) are tagged fine as person; linking them is
  structuring work, not NER.
- Arbitrators (022, `Les arbitres, (Signé) CH. WYBO.`) are tagged as person; their role comes from the
  structuring, not NER.
- Batch 3: `Cle` / `C ne` (OCR of `Cie`) tagged as a person inside a firm name (043, 055); rule: CIE_OCR in
  `conventions.py` and the nested-person drop in the linker. Tag the whole firm name as organization_name, also
  with OCR noise. The misses of parties and receveurs in batch 3 were structuring rules, not NER: the names were
  tagged.
- Batch 4: the firm `A. Coucke et F. Cremmery` (030) tagged as two persons, `Pierre Didesse et De Lincé frères`
  (017) as a person and a firm `De Lincé frères`; rule: FIRM_DECLARED / `declared_firms` in the linker. Tag the whole
  firm name as organization_name, also when it is made of persons' names.
- Batch 4: occupations not tagged: `chef de bureau` (068), `chancelier du consulat d'Espagne` (061). Tag multi-word
  occupations, also titles of office.
- Batch 4: `Kips` (a notary, 061) tagged as person and organization_name at once, and the city `Malines` as an
  organization_name; the person `Joseph Barbe` tagged inside `chaudières Joseph Barbe` (a product, 053). Annotate
  one label per span; a city is never an organisation.

**Possible todo: full occupations in the gold.** GLiNER mostly tags only the head word of an occupation (`négociant`
for `négociant en métal`, `professeur` for `professeur au collège royal`, `notaire` for `ancien notaire`) and missed
`ancien sous-préfet` and `sans profession`. Cause: the gold rarely includes the complement (of ~1,340 occupation
spans in projects 45 + 120: 1,066 one word, 146 several words, 132 a head with the complement outside, mostly
`propriétaire | de vingt actions` and `notaire | à la résidence de …`, where that is right). The linker widens the
spans by rule (`linker.full_occupations`, checked on the gold for false positives; the model's span is kept in
`ner` in the entities file), so nothing is lost now. To improve the model itself: annotate the full occupation,
including `ancien` / `ex-` and the complement, consistently on every task (or harmonise it in `clean_export`), then
retrain the person adapter.

---

# History

## Handoff: GLiNER zero-shot schema / configuration evaluation

Written 2026-11-30 so work can continue on another machine (the Claude Code chat does not travel).

## Goal
Find out whether GLiNER2.5 NER quality on the BelHisFirm texts (French, some Dutch) improves with a better schema or other
zero-shot settings. No training (the old laptop GPU, RTX 3050 Ti, has 4 GB and ran out of memory at batch size 8).

## Ground truth
Label Studio export `project-120-at-2026-11-30-13-35-72c5955f.json` (NOT in git, copy it by hand; default path is
`~/Downloads/`, override with `--export`). 195 tasks, 187 with labels (8 empty dropped), 24 entity types, no relations.
- Treated as gold, but 1,198 of 1,336 labels are unedited pre-annotations of the base model (93 manual, 45 edited).
- About 91% French, 8% Dutch (rough word-list guess), some texts mix both.
- Export label `capital_nominal_value` is now also the schema name (renamed from `capital_numerical_value`).

## What was built
- `src/utils/gliner_utils/gliner_schema_eval.py`: seeded 50/50 dev/test split (88/99, rare types spread over both), coordinate
  search over desc / names / structure / model on dev, thresholds applied after one low-confidence (0.1) run, error analysis,
  and `--final` for the held-out test set (baseline vs best, bootstrap CI, strict span F1, recall on manual/edited labels).
  Reuses `gliner_eval.py` (`score`, `prf`, `bootstrap`, `report`, `norm`).
- `src/processors/text_processor/schema_variants/fix_fr.json` and `fix_bilingual.json`: hand-written descriptions fixing the
  dev confusions (`bilingual` adds Dutch examples). Dutch terms are NOT reviewed by a Dutch speaker.
- Outputs go to `output/gliner_schema_eval/` (gitignored): `dev.json`, `test.json`, `cache/` (raw predictions per config),
  `best_config.json`, `errors_dev.md`, and with `--final` `summary.md`, `results.json`.

## Results so far (dev set, 88 texts, F1 on (type, normalised text))
| config | dev F1 |
|---|---|
| GLiNER2.5, current schema, English names, one pass (baseline, threshold 0.6) | 0.508 |
| no descriptions | 0.373 |
| "e.g." lists removed | 0.463 |
| spaced names | 0.502 |
| French names | 0.534 |
| French names + one pass per domain | 0.570 |
| same with GLiNER2 `fastino/gliner2-multi-v1` (best so far, threshold 0.7) | 0.613 |
| per-type thresholds on the best (tuned on dev, optimistic) | 0.661 |
Differences of ~0.03 are within noise at 88 texts; the bootstrap is only run by `--final`.

Main dev errors (`errors_dev.md`): occupation vs corporate_position, share_nominal_value vs capital_nominal_value,
share_class vs capital_category; `actionnaires` (17 misses) and bare `assemblée` (9) missed; Dutch terms missed; bare numbers
read as number_of_shares / deed_number; person boundary errors.

## Second search (DGX Spark, 2026-11-30, log `output_search2.log`)
Same split (baseline reproduces 0.508). fr/nl = dev F1 on the texts `lang_of` calls French (79) / Dutch (only 9).
| config (model, desc, names, structure) | dev F1 | fr | nl |
|---|---|---|---|
| v25, full, snake, single (baseline) | 0.508 | 0.517 | 0.414 |
| v25, fix_fr, snake, single | 0.587 | 0.601 | 0.405 |
| v25, fix_bilingual, snake, single | 0.560 | 0.569 | 0.456 |
| v25, fix_fr, spaced, single | 0.589 | 0.607 | 0.348 |
| v25, fix_fr, french, single | 0.573 | 0.584 | 0.423 |
| v25, fix_fr, bilingual, single | 0.559 | 0.575 | 0.338 |
| v25, fix_fr, spaced, domain | 0.663 | 0.675 | 0.513 |
| **v2, fix_fr, spaced, domain (best, threshold 0.6)** | **0.699** | **0.710** | **0.574** |
| same, per-type thresholds (tuned on dev, optimistic) | 0.722 | | |
- `fix_fr` beats the baseline descriptions by ~0.08 (optimistic: some examples come from dev texts).
- Bilingual descriptions/names do not pay off: `fix_bilingual` helps Dutch a little but costs French more, `bilingual`
  names are worst. With 9 Dutch dev texts the nl column is noise (one text moves it by several points).
- Lean: one schema (`fix_fr`), no routed Dutch schema. Revisit only with more Dutch gold.
- Coordinate search caveat: `fix_bilingual` and the names options were only tried with v25 + single pass.

## Gold audit (`src/utils/gliner_utils/gold_audit.py`, reports in `output/gold_audit/`)
Second export `project-45-at-2026-11-30-14-42-11c79f2d.json` (NOT in git, copy by hand, on the Spark in `experiments/`):
634 tasks, 618 with labels, 5 duplicate texts, 7 annotators, 239 tasks annotated 2-5 times, median 2 min per annotation.
| person type | p45 gold | p45 unedited pre-annotation | p45 pre→gold F1 | p45 agreement between annotators | p120 unedited / pre→gold F1 |
|---|---|---|---|---|---|
| person | 2775 | 73% | 0.80 | 0.95 | 89% / 0.90 |
| corporate_position | 1932 | 49% | 0.62 | 0.79 | 87% / 0.90 |
| honorific_title | 1229 | 67% | 0.71 | 0.77 | 99% / 0.98 |
| occupation | 923 | 55% | 0.67 | 0.77 | 84% / 0.81 |
- project-45 is usable as gold for the person types (real corrections). Agreement caps corporate_position / occupation /
  honorific_title at ~0.77-0.79: no convention for `M` vs `M.` (period), `receveur`/`notaire` as position or occupation,
  long vs short positions (`président` vs `président du conseil d'administration`), lists of names in one span.
- project-120 is mostly the pre-annotation (one annotator, 30 s per text): use as a second check only. Its
  pre-annotations were NOT made by the current baseline (baseline scores 0.00 on honorific_title there).

## Person benchmark (project-45 dev, 307 texts; types person, honorific_title, occupation, corporate_position)
Log `output_person45.log`, outputs `output/gliner_schema_eval_person45/`. Search per model (`--models v25 v2`).
| config | dev F1 |
|---|---|
| v25 baseline (full, snake, single pass), t 0.3 | 0.513 |
| v25 best: full, french names, person-only pass, t 0.3 | 0.605 |
| **v2 best: full, snake, single pass (= the baseline settings), t 0.5** | **0.718** (per-type thresholds 0.730) |
| v2 fix_fr / spaced / person-only pass | 0.710 / 0.714 / 0.710 |
Per type (dev): person 0.80, occupation 0.68, honorific_title 0.69, corporate_position 0.59 (P 0.81, R 0.47).
Check on all of project-120 (nothing tuned on it): baseline 0.496, v25 best 0.572, v2 best 0.656.
- GLiNER2 beats GLiNER2.5 by ~0.11 on both exports; with GLiNER2 the schema tweaks barely matter (within ±0.01).
- `fix_fr` does not help on project-45 (v25 0.493 vs 0.513): its gain on project-120 was largely fitted to that data.
- Remaining errors are mostly gold conventions: `M.` inside vs outside the person span (164 boundary misses), `le receveur`
  with the article, `actionnaires`/`propriétaire`/`liquidateurs` as corporate_position, corporate_position -> occupation (33).

## Conventions (2026-12-01, `src/utils/gliner_utils/conventions.py`, rescored from cache, no model runs)
- Person misses were titles, not initials: 154 of 181 boundary misses are `M.`/`Mme`/`MM.`/`Me`/`Dr` inside the
  predicted person span (gold `Paul Nygh`, model `M. Paul Nygh`); ~10 are dropped initials (`RUD. ABEL` → `ABEL`).
  → `--strip-titles`: post-processing, predicted persons lose a leading title.
- Gold occupations/positions without article: `--clean-gold` (load time), and `clean_export.py` writes
  `<export>.clean.json` for re-import into Label Studio (project-45: 181 corporate_position + 144 occupation articles,
  plus leading/trailing whitespace on all types; spans whose offsets and text already disagreed are left alone).
- corporate_position merged into occupation as **post-processing** (`--merge-occupation`), not as one schema type:
  keeps the model's own position/occupation decision for the later split, needs no new runs or prompt; it removes the
  type confusions but not the real misses (`actionnaires`, `propriétaire`, `liquidateurs`, `receveur`).
- `--cache-only` (+ `--cache-from`): no model is loaded; every cached config per model is scored.
| project-45 dev (person types) | as exported | + clean gold + strip titles | + merge occupation |
|---|---|---|---|
| v25 baseline (full, snake, single) | 0.513 | 0.607 | 0.646 |
| v25 best (full, french, person-only pass) | 0.605 | 0.669 | 0.709 |
| v2 full, snake, single | 0.718 | 0.797 | 0.823 |
| v2 fix_fr, snake, single (best on dev) | 0.710 | 0.806 | 0.841 |
| v2 full, snake, single on project-120 (check) | 0.656 | 0.710 | 0.738 |
Per type, v2 fix_fr merged: person 0.91 (P 0.94 R 0.89), occupation 0.82, honorific_title 0.67.
v2 `fix_fr` vs plain schema is within ~0.01-0.02 and `fix_fr` was partly written from project-120 texts (and has no
project-120 cache), so the plain schema stays the safer choice. Outputs: `output/person45_rescore_{plain,clean,merged}/`.

## Gold made consistent (2026-12-01, `clean_export.py` → `experiments/project-45-…clean.json`)
Inconsistencies between annotators were per annotator, not per word: receveur = occupation for annotator 16 (109x),
corporate_position for 19 (32x), unlabelled for 15 (45x); propriétaire = corporate_position for 16 (85x), occupation
or nothing for the others; témoins 81% and associés 60% unlabelled; 110 `M`/`MM` honorifics without their period,
36 `.`-only honorifics; 45 person spans with the title inside. honorific vs person was rarely confused.
Conventions decided (user): receveur, propriétaire, notaire → occupation; actionnaires, associés, administrateurs,
commissaires, liquidateurs, mandataire, témoins, président, directeur, secrétaire, scrutateur → corporate_position
(`LEXICON` in `conventions.py`); generic mentions in statutes are labelled too; titles outside the person span, with
their period. Fixes over all annotations of project-45: 325 articles, 223 periods, 81 `.` spans dropped, 64 titles split
off persons (+24 honorifics added), 374 relabelled by the lexicon, 666 missing lexicon labels added.
Not fixable by rule (`output/gold_audit/project-45-…_review.md`, 125 spans): 68 honorifics that look like names or
initials (`Perpète`, `L.`), 32 combined titles (`M. le comte`), broken spans whose offsets and text disagree.
Agreement between annotators (person types, pairwise F1): occupation 0.77 → 0.93, corporate_position 0.79 → 0.89,
honorific_title 0.77 → 0.86, person 0.95 → 0.95 (partly by construction: the same rules were applied to everyone).

Rescored from cache on the cleaned gold (`--export …clean.json --split-export …original.json --strip-titles`, same split;
`--strip-titles` now also gives predicted `M`/`MM`/`Mr` their period):
| project-45 dev | ALL | person | occupation | corporate_position | honorific_title |
|---|---|---|---|---|---|
| v25 baseline (t 0.3) | 0.613 | 0.762 | 0.549 | 0.490 | 0.202 |
| v25 best: full, french, person-only pass | 0.686 | 0.850 | 0.592 | 0.511 | 0.449 |
| v2 full, snake, single | 0.805 | | | | |
| **v2 fix_fr, snake, single (t 0.6)** | **0.829** | 0.926 | 0.815 | 0.687 | 0.772 |
| v2 fix_fr, + merge occupation (t 0.5) | 0.866 | 0.930 | 0.831 (merged) | – | 0.748 |
fix_fr now leads the plain schema by ~0.02: it already put receveur/notaire under occupation and actionnaires under
positions, as the new convention does. Remaining corporate_position errors: misses `actionnaires` x38, `témoins` x33,
`associés` x19, `liquidateurs` x17; false positives `receveur` x32, `comparants` x17 (now not a lexicon word).

## LoRA fine-tuning, person types (prepared 2026-12-01, not run: the Spark's memory is taken by vLLM)
- project-120 checked: already close to the conventions (cleanup changed ~39 spans, 3 to review); ~8 real names
  missing from its gold (`F. De Grom`, `E. Janssens`). Cleaned to `experiments/project-120-…clean.json`.
- Training data `datasets/gliner/person_v1/` (gitignored), `gliner_trainset.py`: dev halves only (project-45 person
  split 307 tasks, project-120 all-types split 88 tasks, so the fix_fr examples' texts stay out of its test half), 10%
  of the tasks held out as val.json; chunks of ≤300 words cut outside entities. train 443 chunks (person 1171,
  corporate_position 757, occupation 412, honorific_title 298; 96 negatives), val 44 chunks.
- `gliner_train.py`: `--desc/--desc-file/--names` train with the names and descriptions used at inference
  (`entity_descriptions`, before: plain snake labels without descriptions), `--val-file` (task-level val, keeps
  negatives), writes `train_config.json` next to the adapter.
- `gliner_compare.py`: fixed configs side by side, zero-shot and adapters (`--adapter KEY=DIR`); zero-shot threshold
  on dev, adapter threshold on the held-out val tasks; reported on the 31 held-out project-45 dev tasks; `--final`
  scores once on project-45 test (306) and project-120 test (99) with bootstrap. Reproduces 0.829 / 0.686 from cache.

### Runs when the GPU is free (check first: `uv run python -c "import torch; print(torch.cuda.is_available())"`,
the remote `fix(uv): cuda` commit takes torch from PyPI on Linux)
```
P=src/processors/text_processor/schema_variants; E45=experiments/project-45-at-2026-11-30-14-42-11c79f2d
E120=experiments/project-120-at-2026-11-30-13-35-72c5955f; T="person honorific_title occupation corporate_position"
# a. zero-shot person_conv on dev, pick the desc per model (fix_fr vs person_conv for v2, full vs person_conv for v25)
uv run python -m src.utils.gliner_utils.gliner_compare --export $E45.clean.json --split-export $E45.json --types $T \
  --strip-titles --extra-schema $P/fix_fr.json $P/person_conv.json --out output/gliner_compare_person \
  --config "v2=v2|fix_fr|snake|single" --config "v2_conv=v2|person_conv|snake|single" \
  --config "v25=v25|full|french|domain" --config "v25_conv=v25|person_conv|french|domain"
# b. train (DESC = the winner per model)
uv run python -m src.utils.gliner_utils.gliner_train --model fastino/gliner2-multi-v1 --domains person \
  --data-dir datasets/gliner/person_v1 --val-file datasets/gliner/person_v1/val.json --batch-size 2 \
  --desc DESC --desc-file $P/fix_fr.json $P/person_conv.json --names snake --out model/gliner/adapters/v2_person
uv run python -m src.utils.gliner_utils.gliner_train --domains person \
  --data-dir datasets/gliner/person_v1 --val-file datasets/gliner/person_v1/val.json --batch-size 2 \
  --desc DESC --desc-file $P/fix_fr.json $P/person_conv.json --names french --out model/gliner/adapters/v25_person
# c. compare on held-out dev tasks, then once on the test halves (add --final), also with --merge-occupation
uv run python -m src.utils.gliner_utils.gliner_compare --export $E45.clean.json --split-export $E45.json --types $T \
  --strip-titles --extra-schema $P/fix_fr.json $P/person_conv.json --out output/gliner_compare_person \
  --adapter v2_lora=model/gliner/adapters/v2_person/person --adapter v25_lora=model/gliner/adapters/v25_person/person \
  --config "v2=v2|DESC|snake|single" --config "v2_lora=v2_lora|DESC|snake|domain" \
  --config "v25=v25|DESC|french|domain" --config "v25_lora=v25_lora|DESC|french|domain" \
  --check-export $E120.clean.json --check-split-export $E120.json
```

## LoRA results, person types (run 2026-12-01, gliner2 2.2.0; logs `output_compare_*.log`, `output_train_v*.log`)
- a. Zero-shot on project-45 dev: `person_conv` beats the earlier best for both models (v2 0.829 → 0.841, v25
  full 0.686 → 0.737; v25 honorific_title drops to 0.23 at its threshold). Optimistic: written from dev errors.
- b. Adapters `model/gliner/adapters/{v2,v25}_person/person` (gitignored), person_conv descriptions, snake (v2) /
  french (v25) names, r=8, batch 2 x 8; both best at epoch 4 of 7 (early stopping), ~5.5 min each.
- c. Held-out project-45 dev tasks (31, 184 entities): v2 0.857, v2+LoRA 0.914, v25 0.753, v25+LoRA 0.878.
- Final, once, test halves (thresholds from dev / held-out val; bootstrap 95% CI, paired difference vs v2 zero-shot):
| | project-45 test (306, 2650 ents) | project-120 test (99, 190 ents) |
|---|---|---|
| v2 zero-shot, person_conv, t 0.6 | 0.833 [0.814, 0.850] | 0.780 [0.715, 0.831] |
| **v2 + LoRA, t 0.8** | **0.901** [0.881, 0.918], +0.068 | **0.890** [0.850, 0.925], +0.109 |
| v25 zero-shot, person_conv, french, t 0.6 | 0.723 [0.700, 0.745] | 0.663 [0.590, 0.729] |
| v25 + LoRA, t 0.5 | 0.859 [0.833, 0.885], +0.026 (n.s.) | 0.894 [0.856, 0.931], +0.114 |
  Per type, v2+LoRA on project-45 test: person 0.931, occupation 0.925, corporate_position 0.853, honorific 0.833.
  With `--merge-occupation`: v2 0.866, v2+LoRA 0.908, v25 0.738, v25+LoRA 0.867 (project-45 test); the adapter
  already removes most occupation/position confusions, so the merge adds only +0.007 on top of it.
- Conclusion: GLiNER2 + LoRA is the best person-type extractor (clearly better than zero-shot on both test sets);
  GLiNER2.5 + LoRA catches up on project-120 but stays behind on project-45. Keep the 4 types separate.

## Improving the adapters (2026-12-01, prepared without GPU)
Error analysis of GLiNER2 + LoRA on project-45 test (the test halves are therefore no longer clean for new choices;
new choices are judged by cross-validation over the dev data): remaining errors were partly conventions (determiners,
combined titles, bourgmestre, initials labelled as titles), partly real (given names alone, unseen role words like
`possesseur`, cut-short roles like `administrateur délégué`).
- Conventions added (user): determiners (`d'`, numbers, `chaque`) stripped like articles; combined titles split
  (`M. le baron` → `M.` + `baron`); bourgmestre/échevin/conseiller → occupation; possesseur, commanditaire, fondateur,
  sociétaire → corporate_position (not in `parts de fondateur`); roles keep a following qualifier (délégué, général,
  spécial, communal, intérimaire, sortant, suppléant, adjoint, solidaire, gérant; not `soussigné`). Exports re-cleaned;
  agreement project-45: honorific 0.89, corporate_position 0.90, occupation 0.94, person 0.95. Review list 111 spans.
- Post-processing (`Post.rules`, `--post-rules`; `--lexicon-recall`), scored from cache, GLiNER2 + LoRA:
  project-45 test 0.906 → 0.912 (rules) → 0.915 (+ recall; partly by construction, the gold has rule-added labels);
  corporate_position 0.861 → 0.886 → 0.901. project-120 test 0.884 → 0.890.
- Data: `datasets/gliner/person_v2/` (new conventions). Unannotated text `experiments/20261130_145300` (JPEGs removed):
  617 Text/Section-header paragraphs, 16k words (~30% of the training text).
- New scripts: `gliner_augment.py` (entity substitution within type, number and language; roles/titles seen ≥2x),
  `gliner_silver.py` (two adapters must agree ≥0.9 with nothing in 0.3–0.9, else the paragraph is dropped),
  `gliner_trainset.py --folds/--fold/--fraction/--add`, `gliner_compare.py` reports a CV fold and saves counts,
  `gliner_cv.py` drives it all (resumable).

### To run when the GPU is free (~3 h for 3 folds, ~1 h per fold)
```
uv run python -m src.utils.gliner_utils.gliner_cv --folds 3            # all folds; rerun to resume after a kill
uv run python -m src.utils.gliner_utils.gliner_cv --folds 3 --summary  # output/cv_person/summary.md
```
Per fold: GLiNER2 on gold, 25/50/75% of gold (learning curve), gold+augmentation, gold+silver, gold+both; GLiNER2.5
on gold. Read: does F1 still rise from 75% → 100% (more data helps)? Do aug / silver beat gold beyond the fold spread?

## Location domain (country, city, street_address; building_name left out) — 2026-12-01, no GPU
Gold audit (project-45, `output/gold_audit_location/`): 85% of location labels are unedited pre-annotation, but a
check for systematic misses found none: of capitalised names after a place cue (`à X`, `demeurant à X`, `en X`),
1407 are labelled as places, 6 not (none real). Before cleanup: agreement city 0.93, street 0.97, country 0.74.
Conventions (user):
- city = the name only; the bracket after it (`Bruxelles (Est)`, `Saint-Gratien (Seine-et-Oise)`) is not in the span
  but kept by post-processing as the city's qualifier (`conventions.city_qualifier`: kind district or place).
- country = country names only, never `belge` / `française` (nationality adjectives dropped).
- a city inside a court, company or street name is labelled too (`tribunal de commerce de [Bruxelles]`): the gold
  already did so in most cases (courts 69/82, companies 36/56, streets 8/15). An earlier count of mine said the
  opposite; corrected before any cleanup was kept.
- street_address = street + number, without a city before it, without trailing punctuation.
Cleanup (`clean_export.py`, all annotations): 124 city brackets, 21 nationalities dropped, 68 cities + 5 countries
added (mostly nested; names labelled ≥3x and ≥90% as that type, free-standing only after a place cue), 5 streets.
After: agreement city 0.96, country 0.97, street 0.97. Review list adds streets without a number (46) and place
names without a capital (10).
One split for all domains: `--split-types person` (gliner_schema_eval, gliner_compare; gliner_trainset's third
source field takes domain names), so the location dev/test texts are the person ones and the caches line up.
Zero-shot, project-45 dev, cleaned gold, from cache (`output/location45_compare`):
| | ALL | city | street_address | country |
|---|---|---|---|---|
| v2, full, spaced, single, t 0.3 | 0.947 | 0.961 | 0.920 | 0.857 |
| v2, + `--post-rules` (city bracket, nationality, street), t 0.2 | **0.953** | 0.961 | 0.942 | 0.875 |
| v25, full, spaced, single, + rules, t 0.6 | 0.885 | 0.897 | 0.862 | 0.824 |
Descriptions for the conventions: `schema_variants/location_conv.json` (to test with the GPU).
GPU steps left: zero-shot `location_conv`, LoRA for both models (`gliner_trainset --domains location` with
`... scope` replaced by `person` as split types), CV (`gliner_cv.py` is still person-only: needs a `--domain` option).
Given 0.95 zero-shot, a location adapter may add little; the CV learning curve decides whether it is worth it.

## Organisation domain (organization_name, corporate_body, legal_structure, office_type) — 2026-12-01, no GPU
business_activity dropped (93 labels, spans of 1–81 words, agreement 0.45). Gold audit `output/gold_audit_org/`.
Inconsistencies found (project-45): bare `société` as legal_structure by annotators 15/17 only (schema says no);
courts as legal_structure (62) vs organization_name (100); registration offices (`Bruxelles (Est)`, `A. S. S. P.`) and
`Moniteur belge` as organisations; corporate_body short vs long (`assemblée générale` vs `… extraordinaire / des
actionnaires`); bare `siège` labelled in 20 of 70 cases.
Conventions (user): determiners stripped (organization_name only a lowercase article: `La Royale Belge` keeps it);
corporate_body = full name with qualifier, bare `assemblée` / `conseil d'administration` labelled; legal_structure
never bare `société` nor a court; courts are organization_name (`tribunal de commerce de Liège`, without `greffe
du`, with the town); registration offices and the Moniteur are not organisations; names lose outer quotes and
trailing punctuation; bare `siège` is an office_type only when a place follows (`son siège à Arlon`), so every
office_type comes with the city it locates (a rule can then link company – seat – city).
Agreement project-45 before → after: corporate_body 0.86 → 0.92, legal_structure 0.66 → 0.87, office_type
0.90 → 0.98, organization_name 0.63 → 0.74.
Zero-shot from cache, project-45 dev, cleaned gold, `--post-rules` (the same conventions on the output):
| | ALL | organization_name | corporate_body | legal_structure | office_type |
|---|---|---|---|---|---|
| v2, full, snake, single | 0.680 | 0.521 | 0.764 | 0.645 | 0.849 |
| **v2, fix_fr, snake, single, t 0.5** | **0.744** | 0.622 | 0.853 | 0.602 | 0.828 |
| v25, full, french, single | 0.587 | 0.419 | 0.701 | 0.484 | 0.683 |
Zero-shot is clearly weaker here than for person (0.84) or location (0.95): the domain where an adapter should help
most. Training data (dev halves): organization_name 277, corporate_body 472, legal_structure 140, office_type 72.
organization_name is always the full, longest name (user): a legal form right before it joins it (`société anonyme
La Réassurance internationale`), a name another annotator of the task labelled longer takes that span, a name inside a
longer one is dropped (and the same on the model output). organization_name agreement 0.74 → 0.87 (partly by
construction); zero-shot v2 fix_fr + rules 0.747 (organization_name 0.631).
Second organisation round (user): newspapers/gazettes are not organisations (like the Moniteur); firms built from
persons (`… et Cie / en C° / et fils / frères`) are organization_name, never person; only companies and courts are
names (no universities, ministries, cour d'appel); courts also in Dutch (`rechtbank van eersten aanleg`), added even
with a town inside; a place name, an office code in brackets, a body (`assemblée`) or a bare legal form labelled as
organization_name is dropped / relabelled. Post-processing: same rules, firm person → organisation and court recall
(every court name is an organisation) only when organization_name is scored (person/location scores untouched).
This round's cleanup is in `experiments/*.clean.next.json` (review lists `*_review.next.md`), NOT yet in `.clean.json`:
the running person/location CV reads `.clean.json`; swap the files once that CV is done.
Agreement project-45 organization_name 0.87 → 0.93 (person unchanged 0.95). Zero-shot, dev, `--post-rules`:
v2 fix_fr 0.788 (organization_name 0.735, corporate_body 0.859, legal_structure 0.637, office_type 0.828);
v2 full 0.761 (organization_name 0.757); v25 french 0.684. Of 285 dev names, the ones still entirely missed are long
company names and firms (`Banque générale pour le Développement…`, `Maisons Selb et Huverstuhl et Phs Van Ommeren`).
Descriptions for the conventions: `schema_variants/org_conv.json`. CV ready, NOT run yet (user: later): `gliner_cv --domain organisation`
(batch 8, learning curve kept). Loaders now keep a task whose labels were all removed by the cleanup as an empty sample.

## Legal / document domain (legal_act, deed_number, archive_reference) — 2026-12-01, no GPU
Not organisation (user): these describe the deed and its registration (legal_act mostly next to persons, cities,
roles, dates; archive_reference next to dates, `receveur`, fees); they keep the schema's own `legal` domain.
Conventions: legal_act = nouns for acts only (user): no determiner or framing (`en liquidation`, `Extrait du
procès-verbal`), no verbs/participles (`Enregistré`, `Déposé`, `approuve`, `nommés`, `réélu`), no generic words
(`la loi`, `votes`, `bilan`, `article`, `actions`) or formulas (`bon pour pouvoir`); archive_reference = the whole
stamp (`volume 208, folio 67, case 3`, `Recueil spécial 1903, numéro 2259`), completed and added by pattern;
deed_number = the number with its marker (`numéro 5922`), never inside a stamp or an article reference.
Missing legal acts are not added by rule (`acte` in `prendre acte`, `statuts` everywhere: too risky).
Agreement project-45: legal_act 0.62 → 0.73 (1445 → 938 labels), deed_number 0.51 → 0.78, archive_reference 0.95 →
0.97. The legal_act head words left are listed at the end of `output/gold_audit/*_review.next.md`.
Zero-shot from cache, dev, `--post-rules` (stamp recall by pattern): v2 spaced 0.618 (legal_act 0.501,
archive_reference 0.906, deed_number 0.727; only 25 deed numbers in dev), v2 fix_fr 0.613 (legal_act 0.526), v25 0.498.
legal_act is the weakest type of all domains zero-shot: the adapter's job. Cleanup in `*.clean.next.json` (with the
organisation round), descriptions `schema_variants/legal_conv.json`, CV domain `legal` ready, NOT run.

## Date and securities domains — 2026-12-01, no GPU (cleanup in `*.clean.next.json`)
**Date** (date, time_period). Conventions: time_period = durations only (user; clock times `onze heures du matin` 56x and
frequencies `chaque année` dropped, dates labelled as time_period relabelled, missing durations `cinq ans` added
outside dates and `tous les … mois`); mine, for veto: dates without leading article/preposition and trailing
punctuation, keeping `courant`/`dernier`/`prochain`; relative dates (`ce jour`, `aujourd'hui`) not labelled.
Agreement project-45: date 0.93 → 0.95, time_period 0.68 → 0.95. Zero-shot dev with rules: v2 full 0.799 (date 0.817,
time_period 0.679), v2 fix_fr 0.764 (time_period 0.768), v25 0.705.
**Securities** (schema domain `share` + new type `amount`). share_nominal_value held every sum of money (133 per
share, 33 capitals, 167 fees, 98 other sums; project-45 has no capital_nominal_value label). Conventions (user):
number_of_shares = number + noun (`deux actions`), no percentages; number_of_votes = every `N voix`/`N stemmen` (by
rule); share_class = any kind of security, bare or specific (`actions`, `obligations`, `parts sociales`, `actions
privilégiées`), also nested in a number of shares, bare `parts` only after a number, not `actions` = lawsuits;
share_nominal_value = value per share; capital_nominal_value = share capital and its changes (by context, incl.
Dutch `kapitaal`; a human capital label stands unless `per share`); **amount** = every other sum (fees, payments,
prices, thresholds, accounts). Mine, for veto: capital_category = kinds of capital and reserves (`capital social`,
`fonds de réserve`, `avoir social`), never a legal form (→ legal_structure) or `actions de capital` (→ share_class).
Agreement project-45: share_class 0.56 → 0.86, share_nominal_value 0.54 → 0.90 (431 → 134), number_of_shares 0.59 →
0.75, number_of_votes 0.10 → 0.87, capital_category 0.85 → 0.98, capital_nominal_value 1.00 (41), amount 0.62 (385).
Zero-shot dev with rules (existing types; amount has no cached predictions): v2 full 0.618 (from 0.405 without rules;
share_class 0.641, number_of_shares 0.615, capital_category 0.718, share_nominal_value 0.857, capital_nominal_value
0.291), v25 0.364.
Files: `schema_variants/date_conv.json`, `securities_conv.json`; CV domains `date`, `securities` ready, NOT run.
`amount` is in `src/processors/text_processor/IEschema.next.json` only: swap it in with the `.clean.next.json` files
after the running CV (a new type changes the single-pass prompt).

**Securities simplified (user, after review): 4 learned tags + exact rules.** The 7-tag version asked the model for
distinctions the span can't show: the money split (per share / capital / other) depends on context and the rule for
it gets only 3 of 13 hand-made project-120 capital labels right; votes vs shares is decided by the noun; share_class
nested in `deux actions` repeated the quantity. Now learned: `quantity` (number + noun with qualifiers: `deux actions`,
`huit cents actions ordinaires`, `cent voix`), `security` (a kind of security not inside a quantity), `amount` (any
sum of money, with the abbreviation's period, without `par action`), `capital_category`. Derived by rule
(`conventions.derive_securities`): number_of_shares / number_of_votes from the quantity's noun (56/56 on project-120
hand labels) and a `money_kind` attribute (share value / capital / other) where the context says so (kept in the
gold's result `meta`). Agreement project-45: amount 0.95, quantity 0.86, security 0.82, capital_category 0.98
(0.90 overall, was 0.59 for the 7 tags). Zero-shot from cache is not meaningful yet: the cached predictions were
made with the old type names (old-type predictions mapped: v2 spaced + rules ≈ 0.56); the 4-tag prompt needs the GPU.
Staged schema `IEschema.next.json`: domain `share` = quantity, security, amount, capital_category (old six types
removed from the learned schema). Bare `capital` is a capital_category (user: it means the capital social), except in a security name (`actions de
capital`); post-processing adds `normalized: capital social` to it. capital_category 183 → 230 labels, agreement 0.96.

## Gold quality pass (2026-12-01, `clean_export.py`: `reanchor` + `quality_pass`, into `*.clean.next.json`)
Automatic (user: deterministic fixes and additions automatic, model suggestions for review):
- broken spans (offsets ≠ text): re-anchored within 60 chars (19) or dropped (10); now 0 mismatches in both exports;
- a title right before a labelled name added (67: `M. Théophile Chesne`); names labelled as titles → person (13,
  `Perpète`); initials labelled as titles merged into the person after them;
- propagation: a string labelled X elsewhere in the same text, and strings labelled ≥5× and ≥95% as X in the export
  (not persons export-wide, not legal acts export-wide), added where unlabelled; every propagated label must pass its
  type's convention (`clean_export.acceptable`): rule-only types (amount, quantity, votes, stamps, deed numbers,
  capital) never propagated, securities/seats/legal forms/names/acts checked, `comparants` never added, `bureau`
  (meeting table) and `sociétés commerciales` (a law) rejected; `dite société` / `société` as legal form or body dropped.
Agreement project-45 over all types: 0.81 (original) → 0.93; per type now 0.73 (legal_act) – 0.98.
Model suggestions for review: `gold_suggest.py` (out-of-fold CV predictions ≥ 0.9, no gold overlap, conventions
passed) → `output/gold_review/project-45-…_person_suggestions.json` (Label Studio tasks: gold as annotation,
suggestions as prediction) + `.csv`: 97 person-domain suggestions in 59 dev texts (50 roles, 22 titles, 18 names,
7 occupations). Other domains after their CVs; the test halves need an adapter trained on all dev data.
Reviewed (by Claude, on the user's request; `souscripteur` decided by the user → corporate_position, now in the
lexicon): 41 of 97 accepted (34 as is, 7 with a fixed type or span: `beheerraad` / `conseil de surveillance` →
corporate_body, `donataire` → corporate_position, `Bervoets Kuhn et Cie` / `L. Van Hoofstadt & C°` → firm as
organization_name, `Bouillet`, `de Saint-Moulin` → person), 56 rejected (`me` pronoun, roles inside a body name,
`parts de fondateur`, `Francfort-s/M.`, persons inside firm names, `Arlon`, generic non-convention words). Kept in
`experiments/gold_additions.json` (per export), applied by `clean_export --additions` after the quality pass; a
reviewed decision relabels a same-span label, replaces labels inside it and drops overlapping labels that break
their convention (`Le docteur` as security, `Bouillet` as city, `administrateurs` as body, `Liquidator` as act).
Also by rule: a lexicon role word labelled as corporate_body → corporate_position (`administrateurs`).

### Swap-in — done 2026-12-01 17:00, after the location CV
`experiments/*.clean.next.json` → `*.clean.json`, `output/gold_audit/*_review.next.md` → `*_review.md`,
`IEschema.next.json` → `IEschema.json`; the previous files are kept as `*.prev.*`. The person and location CVs ran on
the previous gold (`*.clean.prev.json`). Pending CVs (not started, user decides): organisation, legal, date,
securities; learning curve per domain to decide (it adds 3 adapters per fold).

### Location CV (3-fold, held-out project-45 dev tasks, F1)
| config | ALL | country | city | street_address | folds |
|---|---|---|---|---|---|
| v2_zeroshot | 0.949 | 0.955 | 0.960 | 0.915 | 0.968, 0.955, 0.931 |
| v25_zeroshot | 0.873 | 0.889 | 0.883 | 0.839 | 0.881, 0.852, 0.880 |
| v2_gold | 0.947 | 0.955 | 0.951 | 0.931 | 0.930, 0.970, 0.945 |
| v25_gold | 0.949 | 0.955 | 0.945 | 0.959 | 0.943, 0.964, 0.943 |
| v2_aug | 0.943 | 0.977 | 0.944 | 0.936 | 0.937, 0.929, 0.958 |
| v2_silver | 0.958 | 0.977 | 0.956 | 0.959 | 0.948, 0.970, 0.957 |
| v2_both | 0.961 | 0.977 | 0.963 | 0.952 | 0.957, 0.970, 0.958 |

GLiNER2 zero-shot with the rules is already 0.949; a gold adapter alone adds nothing (0.947), silver + augmentation
+1.2 (0.961), within the fold spread (±0.02). The gain is in street_address (0.915 → 0.95). Choice: v2_both if one
adapter per domain is wanted anyway, else zero-shot is good enough for location.

## Structuring: deeds → company + party records (2026-12-01, `src/processors/text_processor/structure/`)
Decisions (user): rules first for linking (GLiNER relations later, only for what rules get wrong); JSON per deed +
persons.csv / companies.csv; input = OCR paragraph folders (page folders now, deed folders later).
- `input.py`: `--unit page` concatenates pages and splits deeds at a section header with an act number
  (`4673. — Name, legal form, à City. — Act.`; 20 sample pages → 27 deeds, 1 continued from an earlier page);
  `--unit deed` takes a folder as a deed. Offsets map back to folder + paragraph file.
- `ner.py` + `domains.json`: every domain with its adapter or zero-shot, conventions as post-processing,
  derived securities types. Update `domains.json` from the CV results.
- `linker.py` v1: parties = persons (+ firms); attributes reachable from the name through connector words only
  (commas, `à`, `demeurant à`, `rue`, `propriétaire de`, …; any other word ends the chain), title and `le notaire`
  before the name; residence city after `demeurant / domicilié à` with its bracket qualifier; quantities → shares or
  votes; a plural role after a list of names (`A, B et C, administrateurs`) goes to all of them; company record from
  the act header and deed-wide patterns (seat = office_type + city, capital, date, registration; courts never the
  company).
- `export.py`: deed JSON with evidence (folder, paragraph, offsets) per value, persons.csv, companies.csv, and Label
  Studio tasks with the links as relations (`--labelstudio`) for the hand-checked evaluation set.
- On project-45 gold entities (`cli gold`): 616 texts, 2842 parties; filled: title 37%, occupation 31%, city 24%, role
  15%, street 8%, shares 5% (many parties are signatures or mentions without attributes). Not yet measured against
  hand-checked links: next step is ~50 deeds corrected in Label Studio from `labelstudio_tasks.json`.
- v2 (2026-12-01, after evaluating the large test deed `experiments/company_deeds/company_deed_large`):
  `merge.py` merges mentions into one record per person per deed (deterministic name matching: surname exact or one
  edit, compatible given names/initials, compound surnames; never across `père`/`fils` or different cities; a bare
  surname joins only an unambiguous person; Splink reserved for cross-deed linking later); `represented_by` /
  `represents` (phrase right before the representative, agreement picks the represented: `représentée` → nearest
  woman or firm); `roles` (founder = listed party or joined to one, partner = listed under a firm `représentée par :`
  with `associés`, subscriber, representative, notary of this or a cited act, witness, registration official,
  else mentioned); `member_of` firm; company `share_count`, `share_value`, `duration`, seat qualifier, founded company
  first (`sous la dénomination de`). Large deed: 155 mentions → 60 persons/firms; all 20 subscriptions (448 shares)
  attached; representation correct for all 6 represented persons. Known limits: `veuve Choisy` = Mme Eyckholt (widow
  alias) not merged; unmarked `Charles Delcourt` left apart when both `père` and `fils` exist.

## Next steps (2026-12-01, superseded by Current state)
1. Run the CV above; keep the best data mix; train it once on all dev data; report the test halves once (caveat).
2. Fix the review spans by hand (111 project-45, 3 project-120); pre-annotate the new paragraphs in Label Studio
   with GLiNER2 + LoRA, starting with the ones the two adapters disagree on (the strongest data lever).
3. Production: `entities.py` to use the adapter's train_config (descriptions, threshold) and `Post` rules, with
   zero-shot passes for the other domains.
4. Other domains: same gold cleanup, search and adapters.

## Environment notes
- `uv` must be on PATH: `$env:Path += ";$env:USERPROFILE\.local\bin"` (Windows).
- `pyproject.toml`: `nvidia-nccl-cu13` restricted to Linux, torch/torchvision come from the PyTorch cu130 index (Windows/Linux).
  On a machine without an NVIDIA GPU torch runs on CPU (slow but fine for memory).
- `gliner_schema_eval.py` uses batch size 4 (a run is killed with exit 137 when the root vLLM server restarts and
  grabs the shared memory; rerun, finished configs are cached), falling back to 1 on CUDA OOM. On the Spark (GB10, unified memory) the
  process is OOM-killed (exit 137) before torch raises, so do not raise it much; a root vLLM server on the Spark can
  take most of the memory. Export path on the Spark: `--export experiments/project-120-at-2026-11-30-13-35-72c5955f.json`.

### Linker v3 (2026-12-01): widow alias, ambiguous same-name persons, place-as-person
- Widow: `X, … veuve de M. Y` gives X `married_name` (Y's surname) and `widow_of` Y; a female mention without given
  names, or with `veuve` before it (`Veuve GUIL. GALLER`), with surname = married name (or married-own, `Choisy-
  Eyckholt`) joins her. `veuve de` is required (a bare `Veuve` in a signature list is not), `épouse X` names the
  husband (no gender from it), daughters with a first name never join. Men and women never merge.
- Ambiguity: a full name without city compatible with ≥2 full-name persons is held apart, then resolved in a share
  subscription list by the order of the comparants (neighbours adjacent among the comparants), père/fils by
  elimination; else `possible_persons`. Large deed: Charles Delcourt père = 4° (Ath, 20 shares), fils = D. (Malines,
  49 shares); `Charles-Henri Delcourt prénommé` and the `Ch. Delcourt` signatures stay possible-both.
- `Malines` as person is an NER error (clean text, `tribunal … de Malines`, conf 0.82): dropped when a one-word
  untitled person is a place elsewhere in the deed or follows a court/district word. Model fix: negatives in the
  person gold at the next retrain.
- Project-45 gold run: 6 widow links, 2 held apart (`Ar. Simonet`, `J. Goethals`, both truly ambiguous).

### Linker v4 (2026-12-02): review of persons.csv against the deed texts
GLiNER found the entities; the errors were the linker's. Changes (`structure/linker.py`, `merge.py`, `export.py`):
- Sections: a deed is followed by annexes (procurations before other notaries, with their own witnesses,
  registration, legalisation). A section opens at a paragraph `Par-devant / Devant Me X, notaire`; the first (or the
  text start of a private deed) is the deed, `Pour expédition` / `Déposé au greffe` close it; the deed must hold the
  statutes. `section` per mention, `sections` per person (CSV), `sections` in the deed JSON. Large deed: deed + 5
  procurations (Van Oudenhove, Grosemans, Despret, Van Schoote, Parmentier).
- Roles: `party` (listed comparant of the deed) + `founder` only when the deed founds the company; `liquidator`
  (`chargés de la liquidation`, by mention or a party's surname); appointments `sont nommés <role> … :` lists →
  administrator / auditor / liquidator / director (`à ces fonctions` refers back; `Et commissaires:` continues);
  witnesses from `en présence de X, occ, et Y, …, témoins`; officials also for legalisation (`(Signé) X, juge`) and
  `aux droits de … par M. X`; `Le receveur, (signé) NAME` recalled by rule when NER missed it (DE LANGE).
- Firms take no role from before their name; `des actionnaires` attaches to no one; `directeur du collège royal`
  is an occupation (a position at an outside institution).
- Merging: notaries by surname + compatible initials (`D.` ⊂ `F.-D.`); OCR comma inside a word (`Jean-Bap, tisse`);
  surname edit distance 2 with the same full first name (`François Decamp` ~ `Descamps`); display name with written-out
  given names (`Alphonse Volant`, `Max Leroy`), all-caps signatures title-cased in the CSV. `Volant fils` = Alphonse
  Volant (user). CSV values listed once.
- Project-45 gold: party 97, founder 7 (paragraph tasks rarely hold the founding sentence), administrator 15,
  auditor 7, liquidator 8, witness 57 → 77, official 168 → 177.
- Gold issue seen: surname-first list names (`M. Masson, Adolphe-Joseph`) annotated as two persons; should be one span.
- Still NER: upper-case signatures missed (`V. COENRAETS`, `Sleyp et Conraets`) → person gold at the next retrain.

### Deed-centred output (2026-12-02): one JSON + one CSV per deed
User: per deed what company is founded / dissolved / … , by whom (persons or companies), by which act, when, where,
before which notary, with the Moniteur act number (from the header; absent in the two examples). Not one table of
all deeds; the deed's topic must not drown in the acts the statutes mention.
- `<out>/<deed_id>/<deed_id>.json` + `.csv`; `entities.json` and `labelstudio_tasks.json` stay at `<out>/`;
  persons.csv / companies.csv are gone. CSV: one row per actor (persons, firms, and the company the deed is about:
  `founded company` / `dissolved company` / `company`), the deed columns repeated on every row.
- `structure/acts.py`: main act from the header when given, else from operative sentences of the deed section
  (conditional statute clauses such as `en cas de`, `pourra`, `sera` do not count): constitution, dissolution, merger,
  modification of statutes, capital increase / reduction, prorogation, closure of liquidation, resignation (a named
  person), appointment (someone named); secondary acts (other matches + apport, liquidator appointment); the deed's
  date and place from its closing formula (French date parser: digits and words, `l'an …, le … du mois de …`), form
  notarial / private, the deed's own registration and deposit, cited earlier acts (date, notary).
- Linker: role `contributor` (`Les comparants sub n° 1 font apport`); the company record keeps only the company
  (name, form, seat, capital, shares, duration); dates / acts / numbers named elsewhere stay in `unlinked`.
- Large deed: constitution (+ appointment, apport), 1880-02-24 Malines, notary F.-D. De Keersmaecker, registration
  Malines 1880-03-02 vol. 58 fol. 42 v° case 2, deposit tribunal de première instance de Malines 1880-03-10, cited
  acts 1864-09-27 and 1872-03-30 (Me Michiels). Small deed: dissolution (+ liquidator appointment), private,
  1880-03-02 Bruxelles, deposit tribunal de commerce de Bruxelles 1880-03-12; company not named (no header).
- Project-45 (paragraph tasks): 50 of 615 get an act (19 constitution, 9 dissolution, 8 closure, 6 modification,
  4 appointment, 3 resignation, 1 merger); most paragraphs hold no operative sentence. Spot checks correct after
  tightening appointment / resignation (statute rules like `Tout associé démissionnaire …` no longer count).
- Registrations and OCR gaps (2026-12-02): the small deed's own registration (3 mars 1880, Bruxelles (Centre), vol.
  197 fol. 48 recto case 7, Gombert; seen on the scan by the user) is not in the OCR text: the layout model left a
  ~300 px band of page_001 without a box (between box 7 and the signatures). `input.layout_gaps` flags such bands
  (gap > 3 single-line heights, per page and column, from index.json bboxes) → `deed.warnings` / CSV `warnings`, plus
  "no registration of the deed found". Large deed: 14 gaps, by their neighbours mostly missing chapter headings
  (before Art. 1, 12, 25) and inventory lines. Re-OCR of the gaps (src/checks/uncovered_ink.py on the page images)
  is left for later (user). `acts.registration()` parses place (with `(Centre)`), date, volume/folio/case, fee and
  receveur, for the deed and for every cited act (small deed: the 1878 constitution registered 1878-12-21, receveur
  Gombert); CSV `cited_acts` column.
- Leftovers and annexes (2026-12-02): `unlinked` is gone. Entities whose information a structured field holds
  (deed date, registration, deposit, cited acts, procuration references, annex records) are dropped; the rest:
  `statutes` (in the articles, grouped by label with counts), `inventory` (after the closing formula: signatures,
  inventories), `deed.annexes[k].other`, and `review` (large deed 22: cities tagged as organisations, inventory
  numbers as deed numbers, a few roles; small deed 0). Each annex is a record: type, notary, date and place, grantor
  → mandatary (`constitue pour son mandataire …`, `donner procuration à …`), witnesses, registration (with receveur),
  legalisation (function, by, date). Large deed: Van Oudenhove 1880-02-20 Gand (Josse → Auguste Hooreman),
  Grosemans 1880-02-21 Bruxelles (Kelecom → Charles Delcourt fils), Despret 1880-02-22 Ath (Descamps → Michel),
  Van Schoote 1880-02-21 Gand (De le Croix → Auguste Hooreman-Driessen), Parmentier 1880-02-23 Gand (Eyckholt →
  Callier). Date parser: `l'an … le vingt et un février` (no comma), the day after the last `le`/`ce`.

### Input = OCR JSON per deed (2026-12-02)
The deeds now come as one OCR JSON per record (`experiments/company_deeds/241_OCR.json`, `243_OCR.json`: record with
record_id, record_title = the Moniteur header, internal_record_number = act number; pages with layout elements in
reading order, `ocr.text` or `ocr_skipped`). The text-box folders and their outputs are deleted.
- `structure/input.py` rewritten: text = elements in reading order without page headers/footers and unread elements
  (one element per paragraph), hyphenation repaired (`confor- mément`, `Gom-BERT` → `Gombert`), evidence per offset
  (page, scan, element id, layout label, bbox); act number, title and header from the record; publication date and
  Moniteur pages from the page headers; warnings for unread tables and layout gaps (none left in 241/243: the new
  layout found the blocks missing before). The folder / page-splitting input is removed.
- CLI: `cli ocr <*_OCR.json or folders> --out …`; per deed `<id>/<id>_NER.json` (deed, company, actors, mentions,
  entities with evidence, statutes, inventory, review), `<id>.csv`, and the NER cache `<id>.entities.json`
  (`--reuse-entities`).
- 241 (act 343, published 1880-03-20, pp. 211–216): constitution of 1880-02-24 at Malines; its own registration is
  Malines 1880-03-02, vol. 303 fol. 14 recto case 8, "pour société 7 francs, et à titre de marché 147 francs",
  receveur De Lange (the vol. 58 ones are the annexed inventories'); 3 tables not read (Annexe A, inventories).
  Actors and roles as before (20 subscribers, 5 administrators, 3 auditors, 5 procurations).
- 243 (act 347): dissolution of 1880-03-02, private, registered Bruxelles (Centre) 1880-03-03, vol. 197 fol. 48
  recto case 7, 7 francs, receveur Gombert (the text the old layout had lost); company not named (the header is the
  act, "Dissolution de Société."). No page header on its page, so no publication date.
- One job per file (2026-12-02): `<id>_NER.json` = the structured record (deed, company, actors, statutes, inventory,
  review); each actor's `mentions` are its occurrences (name with page/element/bbox, section, roles, only the
  attributes found at that spot, resolved_by / possible_persons), no separate mention list. `<id>.entities.json` =
  the complete NER output (every entity with page, scan, element, layout label, bbox); the entity text is re-read
  from the deed text on reuse. 241_NER.json 603 → 292 kB.
- Readable `<file_id>_NER.json` (2026-12-02): top-down `file` (file_id = the OCR record, ocr_file, entities_file,
  pages, scans), `deed` (deed_number = the Moniteur number, title, publication, act {type, secondary}, form, date,
  place, notary, registration, deposit), `company` (with its role: founded / dissolved company), `actors` (id, type,
  name, variants, roles, honorific, merged attributes as plain text, relations as {id, name}; `occurrences` hold the
  evidence), `cited_acts`, `annexes`, `statutes` / `inventory` / `review`, `elements` (page, scan, layout, bbox once
  per element), `processing` (sections, warnings). Evidence = {text, start, end, confidence (3 decimals), element};
  dates {text, iso}; empty fields omitted; `role` → `position`, actor `title` → `honorific`. CSV: `file_id`,
  `deed_number`, `deed_title`, `honorific`. Coverage check against the previous JSON: every text/offset is still
  there except the header string (now deed_number + title) and the old company `header_city`. 241: 292 → 159 kB.

### Organisation CV, best epoch by validation F1 (2026-12-02, 3 folds, held-out project-45 dev tasks)
| config | ALL | organization_name | corporate_body | legal_structure | office_type | folds | old (loss) |
|---|---|---|---|---|---|---|---|
| v2_zeroshot | 0.785 | 0.723 | 0.818 | 0.756 | 0.901 | 0.765, 0.800, 0.790 | 0.785 |
| v25_zeroshot | 0.722 | 0.702 | 0.788 | 0.575 | 0.684 | 0.695, 0.749, 0.724 | 0.726 |
| v2_gold | 0.829 | 0.752 | 0.888 | 0.755 | 0.897 | 0.812, 0.825, 0.848 | 0.806 |
| v25_gold | 0.837 | 0.742 | 0.904 | 0.760 | 0.906 | 0.813, 0.841, 0.853 | 0.816 |
| v2_frac0.25 | 0.787 | 0.742 | 0.816 | 0.744 | 0.868 | 0.835, 0.792, 0.737 | 0.752 |
| v2_frac0.5 | 0.826 | 0.723 | 0.901 | 0.772 | 0.829 | 0.806, 0.840, 0.833 | 0.672 |
| v2_aug | 0.832 | 0.770 | 0.885 | 0.747 | 0.898 | 0.814, 0.829, 0.849 | 0.742 |
| v2_silver | 0.833 | 0.767 | 0.898 | 0.723 | 0.868 | 0.823, 0.842, 0.835 | 0.788 |
| v2_both | 0.836 | 0.784 | 0.887 | 0.747 | 0.874 | 0.830, 0.824, 0.850 | 0.807 |
Selection by F1 (+ 12 validation texts, min 3 epochs) removed the collapses: every adapter now 0.826–0.837 against
0.785 zero-shot (+4–5 points), folds within ±0.02. Learning curve 0.787 (25%) → 0.826 (50%) → 0.829 (100%): flat
after half the gold, more annotation of the same kind helps little. organization_name stays the weak type
(0.72–0.78); augmentation + silver help it most (0.784). Recommendation: GLiNER2.5 + gold (0.837, best
corporate_body / office_type) or GLiNER2 + both (0.836, best organization_name) — equal within noise; GLiNER2 keeps
one base model for all domains. The old loss-selected run is in `*_loss10`.
- 241 review of persons/organisations (2026-12-02), fixes: an occupation / position before a name only across
  punctuation, titles, nobility, `(signé)` and qualifiers (`spécial`, `délégué`, `intérimaire`, `comme`, `de`), and not
  after `mandataire … de` (the principal) — Ligot no longer gets Niemants' `avocat, juge suppléant`; `ledit M. Choisy`
  joins the most recent compatible full name (Horace-Charles Choisy); signature lists `(Signé) …` recall missed names
  (`Veuve Choisy-Eyckholt`) and relabel non-firm organisations (`A, Kelecom`), also `Niemants avocat`; `relatives`
  (son, brother-in-law, child / guardian with inverses: Auguste Hooreman son of Josse, brother-in-law of De le Croix;
  the four Choisy minors children of Eyckholt and Horace-Charles Choisy, Eyckholt guardian); `distinctions`
  (`chevalier de l'ordre de Léopold`); outside institution kept in the occupation (`directeur du collège royal`), but
  `la dite / présente société` is the company itself (position); procuration roles `grantor` / `mandatary` on the
  actors; officials' function / office (`président du tribunal de première instance à Gand`, `receveur à Bruxelles
  (Centre)`); `positions_in` with the organisation (Armand Cabany: associé, gérant, directeur-gérant of A. Cabany et
  Cie). Project-45 gold: officials 177 → 176 (Ledent was wrong), witnesses 77, occupations 882 → 876 and positions
  476 → 471 (wrong attachments removed), 24 relatives.
- Database record vs evidence (2026-12-02): `<id>_NER.json` holds values only (no offsets, confidence, elements,
  occurrences, raw passages, statutes / inventory / review): file, deed (+ `meeting`: the body that met or decided in
  the deed, kind, date, place, chair — operative sentences only, not statute rules), company (+ `securities` the deed
  creates or changes: 241 2,500 actions of 500 francs, 2,052 to the contributor, 448 subscribed), actors (+ `holdings`:
  Descamps' actions au porteur of A. Cabany et Cie), cited acts, annexes, warnings. `<id>.entities.json` holds all
  evidence: every entity (incl. rule ones) with offsets, confidence, element and `used_for` (actor/field, company
  field, deed, statutes, inventory, annex k, review, dropped; a list when shared), elements, sections, passages.
  CSV: one row per actor, deed keys file_id / deed_number / deed_date / act_type / company + the record's actor fields.
  241: 163 → 35 kB (record); occurrences and attribute evidence fully recoverable from the entities file.
  Project-45 gold: 40 meetings (minutes of assemblies), securities in 15 tasks.

## Scaling test: 5 new deeds (2026-12-02)
Input: `experiments/company_deeds/<record_id>-<slug>/OCR.json` (094 modification + partner withdrawal of an SNC, 106
founding of an SNC, 189 founding of an SA with two procurations, 577 minutes of an ordinary + extraordinary general
meeting with a balance sheet, 608 extract of an SNC founding), next to 241 / 243. `input.deeds()` now finds `OCR.json`
and `*_OCR.json` recursively; the id is the record id inside the JSON.
Verification tools (scale to production batches): `structure/qa.py` (per deed: missing deed / company fields, parties
vs list items, allocations, actors without role, parties without city / occupation, lowercase or place names,
possible duplicates, unresolved identities → `qa.csv`, `qa_flags.md`), `structure/regression.py` (re-links the 7
deeds and the 615 project-45 tasks, diffs key metrics against `output/structured/regression_baseline.json`). Every
fix below is a general rule, kept only after the regression diff was reviewed (each change explained or reverted).

Error classes found (examples) and the general fix:
- **Deed record**: founding formulas `voulant former entre eux … une société`, `il a été formé entre` (106, 608);
  closing `Fait en <any> à X le …` (94); extract `Par contrat passé devant Me X, notaire à Y, sous la date du …`
  (608); the deed's own registration = the paragraph that opens with `Enregistré` (94, 577); deposit `du` (189);
  form notarial / minutes / private by the opening; meetings from `procès-verbal de l'assemblée …`, several per deed,
  deed date from the meeting; acts approval of accounts and partner withdrawal; appointment outranks resignation;
  all acts of the title; abbreviation-aware sentences (`MM. Emile Delhaire et Ch. Bivort sont nommés …`).
- **Company**: the Moniteur title parsed (act, legal form, `:` / `sous la raison sociale :`, name, `établie à` seats,
  object): 189 was `Anzin`, now the full name; 577 `Fontaine-l'Evêque`.
- **Linker**: parties after `Entre :` / `formé entre :` / `Est comparu :`; connector words (`également`, `audit`,
  `ancien`, …); a paragraph opening with `Domiciliés / Demeurant` continues the previous one; plural residences
  (`domiciliés`, `tous deux demeurant`) for the persons the list holds (list punctuation only, at most the number
  said); numbered lists share only plural attributes; residence past a long occupation (clause, not chain); roles
  announced before `(Signé)` belong to the next name; `Les administrateurs : (Signé) …` gives the signers their role;
  `signatory`, `relative`, `retiring / incoming partner`, `former administrator / auditor` (`en remplacement de`),
  inline appointments (`MM. A et B sont nommés administrateurs …`), `comme mandataire de M. X` (X represented, a
  party), a listed comparant acting for someone stays a party, several mandataries per procuration, `Par-devant
  nous, X, notaire`; a person name followed by `et Cie` is a firm; the company's own firm is the company (its roles
  move to the company); `comparant`, `prénommé`, … are no occupation; `officier de la Légion d'honneur`.
- **Merging**: compound surnames with a particle (`R. Peters-De Joncker`), an OCR space in a surname (`Fres sont`),
  truncated signature names extended (`J.-R` → `J.-R.-G. Nothomb`), signature initials covering long / compound
  surnames (`J.-F. Capon-Liegeois` = `François Capon-Liegeois`), ambiguous bare surnames (`MM. Devillez`) = one
  unresolved actor with `possible_persons`.
- **Not rules (to the gold / retraining list)**: NER misses `sans profession` (Michout), `commissionnaire` labelled
  corporate_position (should be an occupation: convention / lexicon), cities tagged as organisations, `GOMBERT` as
  city. **OCR / layout**: tables not read (577 balance sheet, 241 inventories) are warnings; hyphenation residues.
Result: QA flags 79 → 9 (4 unresolved identities that the text leaves open, 608 has no registration / seat in its
extract, Michout's missing occupation). Project-45 regression: acts 50 → 61, meetings 40 → 53 (minutes), parties
97 → 113, administrators 15 → 31, auditors 7 → 24, signatories 521, relatives 21, mentioned 1655 → 1094, cities +32,
no lost city / occupation / subscriber (each loss traced and fixed or explained).
Legal CV fold 0 (best epoch by F1): v2_zeroshot 0.578, v2_gold 0.645, v2_aug / v2_both 0.673 (one fold).
