# Handoff: GLiNER zero-shot schema / configuration evaluation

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

## Next steps
1. Fix the 125 review spans by hand in Label Studio (or accept them as noise), then re-import the cleaned export.
2. Decide on `comparants` / `souscripteur` (model calls them positions, gold mostly does not).
3. When the GPU is free: evaluate `schema_variants/person_conv.json` (descriptions written for the convention, incl.
   témoins/associés/liquidateurs/actionnaires as positions, receveur/propriétaire as occupation, titles with period)
   with `--extra-schema` for both models on dev (optimistic: written from dev errors), then `--final` on test.
4. Same exercise for the other domains; `allow_nested`, relations, LoRA adapters not done.

## Environment notes
- `uv` must be on PATH: `$env:Path += ";$env:USERPROFILE\.local\bin"` (Windows).
- `pyproject.toml`: `nvidia-nccl-cu13` restricted to Linux, torch/torchvision come from the PyTorch cu130 index (Windows/Linux).
  On a machine without an NVIDIA GPU torch runs on CPU (slow but fine for memory).
- `gliner_schema_eval.py` uses batch size 4 (a run is killed with exit 137 when the root vLLM server restarts and
  grabs the shared memory; rerun, finished configs are cached), falling back to 1 on CUDA OOM. On the Spark (GB10, unified memory) the
  process is OOM-killed (exit 137) before torch raises, so do not raise it much; a root vLLM server on the Spark can
  take most of the memory. Export path on the Spark: `--export experiments/project-120-at-2026-11-30-13-35-72c5955f.json`.
