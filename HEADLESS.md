# Running BelHisHAAI headless

`belhishaai` opens the dashboard. With `--headless` it runs the same pipeline without the dashboard, configured
only by flags, and writes its log to the terminal. Use headless mode on a server, over SSH, in a `tmux`/`screen`
session, from a script or in a scheduled job.

```bash
uv run belhishaai --headless --pages /path/to/scans
```

Without `--output`, every run gets its own folder in the repo, named after when it started, wherever you start
it from: `output/pipeline-test/20261130_134413`. The log shows it on the `output:` line.

`uv run python main.py --headless ...` does the same.

A headless run does what the dashboard's RUN PIPELINE button does:

- checks the paths;
- warns when the vLLM server is unreachable and STRUCTURING will run;
- runs the selected stages in one pipeline process, so the models are loaded once, and lets them overlap: every
  record's tables are transcribed as soon as the record is split off and structured by vLLM while the next records
  are split and the OCR stage runs (GLM-OCR and YOLO use this machine's GPU, structuring the vLLM server, so neither
  waits for the other); the stage lines in the log then overlap too;
- marks when each stage and sub-stage starts and ends;
- ends with the timeline and a summary of every error.

Press Ctrl+C to abort; the pipeline process is stopped.

When the run reads with GLM-OCR (record headers, tables, body text) and `--glm-url` is on this machine, `belhishaai`
starts the GLM-OCR server itself if it isn't running yet (`src/utils/start_glm_ocr_vllm.sh`, Docker, about a minute)
and stops it again afterwards, unless `--keep-glm-server`. A server that was already running is left alone. The
dashboard does the same when you press RUN PIPELINE, and stops a server it started when you quit it. If the server
can't be started, the run goes on with GLM-OCR in-process, with a warning.

## Flags

Every dashboard field has a flag. Without `--headless`, these flags are refused instead of silently ignored, except
`--test-connection`, which never opens the dashboard.

### Mode

| Flag | Default | What it does |
|---|---|---|
| `--headless` | off | Run without the dashboard, configured by the flags below |
| `-h`, `--help` | | List the flags and exit |

### Paths

| Flag | Dashboard field | Default | What it does |
|---|---|---|---|
| `--pages PATH` | PAGES (input dir) | none | Folder of scanned pages. Required when the `records` stage runs |
| `--output PATH` | OUTPUT (output dir) | a new `output/pipeline-test/<datetime>` in the repo | Output folder shared by all stages. A path you give is used as it is, relative to where you start `belhishaai` |
| `--skip-pages N` | Skip pages | `0` | Start after the first N pages of `--pages` (in file-name order), so at page N+1. `records` stage, `--text-output` and `--tables-only` only |
| `--sample N` | Sample | `0` (all) | Only process N pages, from the first page after `--skip-pages` on. `records` stage, `--text-output` and `--tables-only` only |

`--skip-pages` and `--sample` pick consecutive pages, not random ones, since a record runs over several pages. The
first page processed starts the `TITLE_PAGES` record, like the first page of a volume. The log says which pages run:
`Processing 3 of 1516 page(s): page 477 to 479 (..._0477.tif to ..._0479.tif)`.

### Stages

| Flag | Dashboard field | Default | What it does |
|---|---|---|---|
| `--stages STAGE [STAGE ...]` | STAGES checkboxes | `records tables ocr` | Stages to run, always in pipeline order: `records` (1/3 RECORD SPLITTING), `tables` (2/3 TABLE PROCESSING), `ocr` (3/3 OCR + EXPORT) |
| `--table-steps STEP [STEP ...]` | Table sub-stage checkboxes | `crop transcribe structure excel` (not `parse`) | Sub-stages of `tables`, always in pipeline order: `crop` (2a TABLE DETECTION), `transcribe` (2b OCR TRANSCRIPTION), `structure` (2c STRUCTURING), `parse` (2d RULE PARSING), `excel` (2e EXCEL EXPORT) |
| `--text-output` | (headless only) | off | Instead of the stages: per page only the layout and the OCR of its text boxes, every paragraph in its own file, then stop. No records, tables or exports (see [Text output only](#text-output-only)) |
| `--tables-only` | (headless only) | off | Instead of the stages: per page only the layout and its tables, through the sub-stages of `--table-steps`. No record splitting, body OCR or PDF/CSV (see [Tables only](#tables-only)) |

`parse` (2d RULE PARSING) is a post-processing step that doesn't run unless you ask for it. It splits the addresses
of shareholder registers into parts (with the geonames gazetteer), adds a gender and turns counts in words into
numbers (`aantal_berekend`). Without it, a register keeps what the model read, as printed: name, profession,
address, and the count in words next to the count as printed (e.g. "dix" / "10"), and the Excel export leaves its
computed columns empty. Run it later on an existing output, then export again:

```bash
uv run belhishaai --headless --stages tables --table-steps parse excel --output output/pipeline-test/<datetime>
```

You can skip a stage to resume a partial run, as long as the output of the earlier stages is already in `--output`.
A run without `records` therefore needs `--output`: the dated default folder of a new run is empty, so it is refused.
Continue a test run by giving its folder:

```bash
uv run belhishaai --headless --stages tables ocr --output output/pipeline-test/20261130_134413
```

### Advanced

| Flag | Dashboard field | Default | What it does |
|---|---|---|---|
| `--weights PATH` | YOLO weights | `model/best.pt` | YOLO layout model weights |
| `--vllm-model NAME` | vLLM model | `qwen3.6-35b-nvfp4` | Model served by vLLM, used by STRUCTURING |
| `--vllm-url URL` | vLLM base URL | `http://localhost:8000/v1` | vLLM OpenAI-compatible base URL |
| `--test-connection` | TEST CONNECTION | | Only check whether vLLM is reachable at `--vllm-url`, then exit. Needs no `--headless` |
| `--glm-url URL` | GLM-OCR server URL | `http://localhost:8100/v1` | The GLM-OCR server that reads record headers, tables and body text, many crops at once (start it with `src/utils/start_glm_ocr_vllm.sh`). When it can't be reached, GLM-OCR runs in-process instead, about 7x slower, with a warning |
| `--glm-local` | GLM-OCR server URL left blank | off | Run GLM-OCR in-process (transformers, with `--glm-checkpoint`) instead of on its server |
| `--keep-glm-server` | (the dashboard keeps it until you quit) | off | Leave the GLM-OCR server running after the run when `belhishaai` started it, so the next run doesn't wait for it |
| `--glm-checkpoint PATH` | GLM-OCR checkpoint | `GhentCDH/GLM-BelHisFirm-OCR-Tabular` (Hugging Face) | GLM-OCR checkpoint for the header, body and table transcription: a merged checkpoint folder or a Hugging Face id |
| `--concurrency N` | Structuring concurrency | `8` | Structuring calls in flight against the vLLM server at once |
| `--focus-shareholders` | Focus shareholders only | off | Only keep an image copy next to the JSON of tables that are shareholder registers |
| `--correct-bbox` / `--no-correct-bbox` | Correct layout boxes | on | Extend layout boxes with the text around them that belongs to them: a line a box cuts through or that sticks out of it, or a single missed line right against it |
| `--missing-bbox` / `--no-missing-bbox` | Add boxes for missed text | on | Add a Text region for text that lies outside every layout box, so it is read by the OCR stage as well |
| `--output-layout` | Save layout images | off | Save the layout of every page drawn on it to a `layout/` folder in its record, to check it by eye (see below) |

The two layout fixes run during layout detection. The log says, for every page, which boxes were extended (from
which box to which, and why) and which Text regions were added. Each record's `layout.json` stores the settings it
was made with. A later stage with different settings detects the layout again, instead of reusing one made with
other settings.

## Layout images

With `--output-layout`, every record folder gets a `layout/` folder with one image per page, named like the pages
(`layout/page_001.jpg` next to `page_001.jpg`). It is the same drawing as `src/utils/yolo_training/visualize.py`:

- every layout region in its class colour, labelled with its class and confidence, and `corrected` when the layout
  fixes extended it;
- the Text regions added for missed text in red, labelled `Text missed` with their share of the page and their lines;
- under the boxes, a heatmap of the ink outside every box: blue is paper texture, yellow to red is text.

The `records` stage draws them as it detects the layout. The `tables` and `ocr` stages draw them for a record
without a `layout/` folder (from a run without `--output-layout`), or when they detect its layout again. A new
`records` run on the same output folder removes the old drawings with the old pages.

## Text output only

`--text-output` runs instead of the stages, as a short run of its own: for every page only the layout (with the
layout fixes) and the OCR of its text boxes, every paragraph (one layout region) in its own file, and then it stops.
It doesn't split records (so no header reading), doesn't touch tables and writes no JSON, PDF or CSV.

```text
<output>/<page name>/page.jpg            the page, downsampled to at most 2000 px on its longest side
<output>/<page name>/paragraph_001.txt   the text of every text region, in reading order (left column, then right)
<output>/<page name>/paragraph_001.jpg   the crop GLM-OCR read that text from, at full resolution
...
<output>/<page name>/paragraphs.json     the page's original size and scale, and per paragraph its text file,
                                         crop, YOLO label, bbox and column
<output>/<page name>/layout.jpg          with --output-layout: the layout drawn on the page
```

The bboxes in `paragraphs.json` are in the original page's pixels; multiply them by `page.scale` for `page.jpg`.
A crop is its bbox plus the 5 px padding the OCR adds. Expect about 4 MB per page.

Tables, pictures, formulas and captions are skipped, so they have no paragraph; the log says how many per page.
It needs `--pages`, and takes `--output`, `--skip-pages`, `--sample`, `--weights`, `--glm-checkpoint`, the layout
fix flags and `--output-layout`. `--stages` and `--table-steps` are refused with it. A rerun into the same folder
replaces the paragraph files of the pages it reads.

## Tables only

`--tables-only` runs instead of the stages: for every page the layout (with the layout fixes), and every page with
a table becomes a one-page record folder on which the usual table sub-stages run. There's no record splitting (so
no header reading), no body OCR and no PDF or CSV. Pages without a table are skipped; the log says how many tables
and captions every page has.

```text
<output>/<page name>/page_001.jpg        the page
<output>/<page name>/layout.json         its layout
<output>/<page name>/layout/page_001.jpg with --output-layout: the layout drawn on the page
<output>/<page name>/tables/...          as from the tables stage: _crops/ (every table with the caption directly
                                         above it), _transcriptions/, then the JSON, parsing and Excel files
```

Every table gets a title, in three steps: the Caption directly above it, else the nearest Section-header before it
(same column, no other table in between); else the nearest Text boxes above it, the first that reads as a title
(at most 8 words with a word like actif, passif, débit, crédit, doit, avoir, bilan, profits et pertes); else
none (`null`). The `transcribe` sub-stage reads it into `tables/_transcriptions/<stem>_title.json`, and the
`structure` sub-stage puts it in the table's JSON (`title`, with its source and bbox), its structured title (when
the model found none) and so the Excel file. Before structuring, every table is routed to its kind: shareholder register, financial statement or other (a grid
such as a land register). Rules on the title (Actif, Passif, Débit, Crédit, Bilan, actionnaires, ...) and the text
(persons holding shares; amounts with a printed currency) decide most tables, a short model call the rest. Each kind
is structured with its own prompt, and the decision and its reason are kept in the table's JSON under `table_kind`.

Every table also gets a `statement_heading` in its JSON (next to `title` and `bbox`) and in `tables_index.json`:
the Section-header above it with a year, e.g. "Bilan au 31 décembre 1911", with its `year` and `date`
(1911-12-31) parsed, French and Dutch. A statement heading without a year ("Profits et pertes.") keeps its own text
and takes the date of the heading with a year further up, or of the table before it (`date_from`). A part with
nothing above it, like a Crédit that starts a new column or page, takes the heading of the table before it (`from`).
Tables under another kind of header (an act's title, a "Procès-verbal") get none.

The `transcribe` sub-stage reads every table twice with GLM-OCR: as plain text (`tables/_transcriptions/<stem>.txt`)
and cell by cell with its "Table Recognition:" prompt (`<stem>.html`). The default checkpoint, `GhentCDH/GLM-BelHisFirm-OCR-Tabular`, is fine-tuned
on the table annotator's corrections for that second read (`src/utils/glm_training`): on held-out tables it puts 78%
of the cells in the right row and column. The `structure` sub-stage gives the model both: the words and numbers come
from the plain text, which value is in which row and column from the cells. A grid read without a table, with the
whole table in one cell or caught in a repetition loop is left out (a `[ WARN ]` line), and that table is structured
from the plain text alone. The cells used are kept in the table's JSON under `grid_text`. Records transcribed before
get only the grid read added on the next run; JSON files that exist are not structured again (delete them to redo).

A table whose transcription looks read column by column (one cell per line, a layout GLM-OCR hasn't seen, such as a
concession table with merged cells) is still structured, but gets an `ocr_warning` in its JSON and in
`tables_index.json`, and a `[ WARN ]` line in the log, so you can check it or add it to the GLM-OCR training data.

Financial statements are structured as rows in a
section > subsection > item hierarchy, with subtotals and totals: every row's `parent` is the section or subsection
it belongs to (sections and totals never have one, subsections and subtotals always do), and every amount carries
the currency printed next to it (`{"amount": "631 82", "currency": "fr."}`, empty where none is printed). The
`structure` sub-stage checks those rules after the model and repairs what breaks them; every repair is listed under
`hierarchy_fixes` in the table's JSON and logged. The Excel/CSV rows have `niveau` (depth), `ouder` (parent) and a
`valuta` column per amount. Table boxes don't overlap: one that lies inside a bigger one is
dropped (logged per page), two that partly overlap are cut back to the middle of their overlap. This holds for the
normal tables stage too.

`--table-steps` picks the sub-stages as in a normal run, e.g. `--table-steps crop transcribe` to check the crops
and their transcriptions without the vLLM server. It needs `--pages`, and takes `--output`, `--skip-pages`,
`--sample`, the vLLM, GLM-OCR and layout flags and `--output-layout`. `--stages` and `--text-output` are refused
with it. Continue such a run with the tables stage on its folder, e.g. `--stages tables --table-steps structure
parse excel --output output/pipeline-test/<datetime>`.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | The run completed without errors |
| `1` | The run failed, a flag is wrong or missing, or `--test-connection` could not reach vLLM |
| `2` | The run completed, but errors were logged (listed at the end of the output) |
| `130` | Interrupted with Ctrl+C |

## Output

The pipeline's own log, with these lines added:

```text
=== PIPELINE START (headless) ===
  1/3  RECORD SPLITTING        PENDING
  2/3  TABLE PROCESSING        SKIPPED
  ...
  layout fixes: correct-bbox on, missing-bbox on, layout images off
  output: /path/to/repo/output/pipeline-test/20261130_134413, pages 477 to 479
$ <the pipeline command that runs>
>>> 1/3  RECORD SPLITTING  RUNNING
Layout of page 2/3: EHC_B665_O_2025_1912_III_0477.tif
Layout fixes: 1 box(es) extended, 1 Text region(s) added for missed text
  extended Text box [1719, 3401, 3163, 3459] -> [1719, 3401, 3163, 3522] with the single missed line below it
  added Text region [133, 1273, 1656, 1417] for missed text (~2 line(s), 0.09% of the page in ink)
...
>>> 1/3  RECORD SPLITTING  DONE 11s
=== TIMELINE ===
1/3  RECORD SPLITTING               11s
TOTAL                               12s

Pipeline complete.
```

Every line of the pipeline starts with the stage it comes from, e.g. `[records]`, `[tables.transcribe]`,
`[tables.structure]`, `[ocr]`, since stages run at the same time. On a terminal each stage has its own color (light
blue for records, sand for table transcription, lavender for structuring, peach for parsing and Excel, mint for OCR),
in the dashboard too; errors and warnings stay red and orange. Set `NO_COLOR=1` for plain text.

A stage that logged errors ends with `⚠ N ERR  DONE`. A run with errors ends with every error in full, each with
the stage it happened in.

## Examples

```bash
# The whole pipeline
uv run belhishaai --headless --pages input/staatsblad_1923 --output output/run_042

# A quick test on 20 pages from page 101 on, into a new output/pipeline-test/<datetime>, with the layout images
uv run belhishaai --headless --pages input/staatsblad_1923 --skip-pages 100 --sample 20 --output-layout

# Split the records and save the layout images, to check the layout before the other stages
uv run belhishaai --headless --stages records --pages input/staatsblad_1923 --output output/run_042 --output-layout

# Only split the records, without the layout fixes
uv run belhishaai --headless --stages records --pages input/staatsblad_1923 --output output/run_042 \
    --no-correct-bbox --no-missing-bbox

# Only the text: layout and text boxes of 20 pages, every paragraph in its own file, with the layout drawings
uv run belhishaai --headless --text-output --pages input/staatsblad_1923 --skip-pages 100 --sample 20 --output-layout

# Only the tables of 50 pages: crop and transcribe them (no vLLM needed), with the layout drawings
uv run belhishaai --headless --tables-only --pages input/staatsblad_1923 --sample 50 --table-steps crop transcribe --output-layout

# Redo the parsing and Excel export of the tables of an earlier run
uv run belhishaai --headless --stages tables --table-steps parse excel --output output/run_042

# Tables and OCR against another vLLM server, with other weights
uv run belhishaai --headless --stages tables ocr --output output/run_042 \
    --weights model/large_finetune/best.pt --vllm-url http://gpu-server:8000/v1 --concurrency 16

# Check the vLLM server
uv run belhishaai --test-connection --vllm-url http://gpu-server:8000/v1

# Keep running after you log out, with the log in a file
nohup uv run belhishaai --headless --pages input/1912 --output output/1912 > run_1912.log 2>&1 &
```

## The pipeline CLI underneath

Headless mode and the dashboard both run `src.processors.record_processor.cli`. You can also run it yourself. It
has the same options, but without the stage timeline, the error summary or the vLLM check:

```bash
uv run python -m src.processors.record_processor.cli --stage records --pages /path/to/scans --output /path/to/output
```

| Flag | Default | What it does |
|---|---|---|
| `--stage STAGE [STAGE ...]` | required | `records`, `tables`, `ocr`, or `all` for the three in order; or `text` or `tables-only` on its own (what `--text-output` and `--tables-only` run) |
| `--pages PATH` | none | Folder of scanned pages, required for `records` |
| `--output PATH` | a new `output/pipeline-test/<datetime>` | Output folder shared by all stages (relative to where you run it). Required without `records` |
| `--skip-pages N` | `0` | `records`, `text` and `tables-only` only: start after the first N pages |
| `--sample N` | `0` (all) | `records`, `text` and `tables-only` only: only process N consecutive pages from there on |
| `--weights PATH` | `model/best.pt` | YOLO layout model weights |
| `--vllm-url URL` | `http://localhost:8000/v1` | vLLM OpenAI-compatible base URL |
| `--vllm-model NAME` | `qwen3.6-35b-nvfp4` | Model name served by vLLM |
| `--table-steps STEP [STEP ...]` | all but `parse` | Sub-stages of `tables`: `crop transcribe structure parse excel` |
| `--glm-url URL` | `http://localhost:8100/v1` | GLM-OCR server, falls back to in-process when unreachable |
| `--glm-local` | off | Run GLM-OCR in-process instead of on its server |
| `--glm-checkpoint PATH` | `GhentCDH/GLM-BelHisFirm-OCR-Tabular` | GLM-OCR checkpoint, a folder or Hugging Face id (in-process, and for a server started by the run; a server that already runs serves the checkpoint it was started with) |
| `--concurrency N` | `8` | Structuring calls in flight against vLLM at once |
| `--focus-shareholders` | off | Only keep an image copy next to the JSON of shareholder registers |
| `--no-grid-read` | grid read on | Don't read the tables with "Table Recognition:" as well; structure from the plain text only |
| `--correct-bbox` / `--no-correct-bbox` | on | Extend layout boxes with the text that belongs to them |
| `--missing-bbox` / `--no-missing-bbox` | on | Add a Text region for text outside every layout box |
| `--output-layout` | off | Save the layout of every page drawn on it to a `layout/` folder in its record |
| `--sequential` | off | Run the stages one after the other instead of overlapping them (for clean logs or to compare) |

Its exit code is `0` on success, `1` when the pipeline crashed and `2` when a flag is wrong.
