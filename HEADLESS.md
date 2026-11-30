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
- runs the selected stages in one pipeline process, so the models are loaded once;
- marks when each stage and sub-stage starts and ends;
- ends with the timeline and a summary of every error.

Press Ctrl+C to abort; the pipeline process is stopped.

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
| `--skip-pages N` | Skip pages | `0` | Start after the first N pages of `--pages` (in file-name order), so at page N+1. `records` stage and `--text-output` only |
| `--sample N` | Sample | `0` (all) | Only process N pages, from the first page after `--skip-pages` on. `records` stage and `--text-output` only |

`--skip-pages` and `--sample` pick consecutive pages, not random ones, since a record runs over several pages. The
first page processed starts the `TITLE_PAGES` record, like the first page of a volume. The log says which pages run:
`Processing 3 of 1516 page(s): page 477 to 479 (..._0477.tif to ..._0479.tif)`.

### Stages

| Flag | Dashboard field | Default | What it does |
|---|---|---|---|
| `--stages STAGE [STAGE ...]` | STAGES checkboxes | `records tables ocr` | Stages to run, always in pipeline order: `records` (1/3 RECORD SPLITTING), `tables` (2/3 TABLE PROCESSING), `ocr` (3/3 OCR + EXPORT) |
| `--table-steps STEP [STEP ...]` | Table sub-stage checkboxes | `crop transcribe structure parse excel` | Sub-stages of `tables`, always in pipeline order: `crop` (2a TABLE DETECTION), `transcribe` (2b OCR TRANSCRIPTION), `structure` (2c STRUCTURING), `parse` (2d RULE PARSING), `excel` (2e EXCEL EXPORT) |
| `--text-output` | (headless only) | off | Instead of the stages: per page only the layout and the OCR of its text boxes, every paragraph in its own file, then stop. No records, tables or exports (see [Text output only](#text-output-only)) |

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
| `--glm-checkpoint PATH` | GLM-OCR checkpoint | `model/glm-ocr` if present, else the base GLM-OCR model | Fine-tuned GLM-OCR checkpoint for the header, body and table transcription |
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
| `--stage STAGE [STAGE ...]` | required | `records`, `tables`, `ocr`, or `all` for the three in order; or `text` on its own (what `--text-output` runs) |
| `--pages PATH` | none | Folder of scanned pages, required for `records` |
| `--output PATH` | a new `output/pipeline-test/<datetime>` | Output folder shared by all stages (relative to where you run it). Required without `records` |
| `--skip-pages N` | `0` | `records` and `text` only: start after the first N pages |
| `--sample N` | `0` (all) | `records` and `text` only: only process N consecutive pages from there on |
| `--weights PATH` | `model/best.pt` | YOLO layout model weights |
| `--vllm-url URL` | `http://localhost:8000/v1` | vLLM OpenAI-compatible base URL |
| `--vllm-model NAME` | `qwen3.6-35b-nvfp4` | Model name served by vLLM |
| `--table-steps STEP [STEP ...]` | all five | Sub-stages of `tables`: `crop transcribe structure parse excel` |
| `--glm-checkpoint PATH` | `model/glm-ocr` if present, else the base model | Fine-tuned GLM-OCR checkpoint |
| `--concurrency N` | `8` | Structuring calls in flight against vLLM at once |
| `--focus-shareholders` | off | Only keep an image copy next to the JSON of shareholder registers |
| `--correct-bbox` / `--no-correct-bbox` | on | Extend layout boxes with the text that belongs to them |
| `--missing-bbox` / `--no-missing-bbox` | on | Add a Text region for text outside every layout box |
| `--output-layout` | off | Save the layout of every page drawn on it to a `layout/` folder in its record |

Its exit code is `0` on success, `1` when the pipeline crashed and `2` when a flag is wrong.
