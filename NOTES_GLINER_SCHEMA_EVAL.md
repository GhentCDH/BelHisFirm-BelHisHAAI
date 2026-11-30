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

## In progress / next steps
1. The second search (with `fix_fr`, `fix_bilingual` and the new `bilingual` names option) was still running when this was
   written; its log was `output_search2.log` (gitignored). Rerun it on the new machine, cached configs are skipped:
   ```
   uv run python -m src.utils.gliner_utils.gliner_schema_eval --extra-schema src/processors/text_processor/schema_variants/fix_fr.json src/processors/text_processor/schema_variants/fix_bilingual.json
   ```
2. Read the per-language dev F1 it prints (fr / nl). Question to answer: one bilingual schema or separate French and Dutch
   schemas? Current lean: one bilingual schema (mixed-language texts, only ~16 Dutch texts), unless Dutch F1 improves clearly
   with a routed Dutch schema.
3. Optionally write more hand-edited variants from `errors_dev.md` (extra files for `--extra-schema`), keeping in mind dev is
   then optimistic (some examples in `fix_fr.json` come from dev texts, e.g. `Péruwelz`).
4. Run `--final` once, with the chosen config, to score baseline vs best on the test set. Do not tune on test.
5. Decide whether to adopt the winner: `IEschema.json` is not changed except for the rename; the best schema is not yet saved
   as `IEschema.best.json` (the script does not write it yet).
6. Not done: `allow_nested` axis, plain-extract vs `batch_extract_long`, relations (no gold), LoRA adapters.

## Environment notes
- `uv` must be on PATH: `$env:Path += ";$env:USERPROFILE\.local\bin"` (Windows).
- `pyproject.toml`: `nvidia-nccl-cu13` restricted to Linux, torch/torchvision come from the PyTorch cu130 index (Windows/Linux).
  On a machine without an NVIDIA GPU torch runs on CPU (slow but fine for memory).
- `gliner_schema_eval.py` uses batch size 2 and falls back to 1 on CUDA OOM; with more memory raise it in `Runner._batch`.
