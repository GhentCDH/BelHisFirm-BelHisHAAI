""" Table processing as five sub-stages that each read and write a record's "tables" folder,
so any of them can be skipped or run again on its own (same split as BelHisFirm-TaPro):

    crop        tables/_crops/<stem>.png + crops.json     table (+ caption) crops from the page layout, and the
                tables/_crops/<stem>_title*.png           table's title: its caption, else the section header before
                                                          it, else the Text boxes above it that could be one
    transcribe  tables/_transcriptions/<stem>.txt         GLM-OCR plain text per crop
                tables/_transcriptions/<stem>.html        and its grid read ("Table Recognition:", HTML cells, see
                                                          grid_read.py), unless TableConfig.grid_read is off
                tables/_transcriptions/<stem>_title.json  and its title (see transcribe_title), text null if none
                tables/_transcriptions/<stem>_heading.json   and its statement heading: the Section-header above it
                                                          with a year, e.g. "Bilan au 31 décembre 1911" (see
                                                          read_headings), with that date and year parsed
    structure   tables/<stem>.json (+ <stem>.png)         schema-constrained JSON via vLLM
    parse       tables/<stem>.json, in place              gender, address and share count rules - a post-processing
                                                          step, not run by default (DEFAULT_TABLE_STEPS): ask for it,
                                                          also later on an existing output
    excel       tables/<stem>.xlsx + <stem>.csv           flattened workbook and CSV per table

Every table is first routed to its kind (routing.py: shareholder register, financial statement or other, by rules on
its title and text, else by the model) and then structured with the prompt and schema of that kind only (other
tables, grids such as land registers, get a grid prompt: one row per printed line); the
decision is kept in its JSON under "table_kind". A generic table's rows (a financial statement) follow a section > subsection > item hierarchy, with the currency per
amount; the structure sub-stage checks and repairs that hierarchy (hierarchy.py) and keeps every repair in the
table's JSON under "hierarchy_fixes".

The structure sub-stage gets the plain text and, when the grid read is usable (a table with cells, no repetition
loop), its cells as well: the words and numbers come from the plain text, which value is in which row and column from
the cells. The cells are kept in the table's JSON under "grid_text" (null without a usable grid read).

A financial statement gets its two reads merged first (merge.py): when its grid read lost or misplaced no value, the
model gets one table, the grid's rows and columns with the plain read's text and rules; otherwise the plain text
leads, with the cells as a hint and what was wrong with them. Its structured rows are then checked to add up
(sums.py): the result is logged and kept, with how the table was structured, in its JSON under "structuring".

A table whose transcription looks read column by column instead of row by row (a layout GLM-OCR has not seen, see
ocr_check.py) is still structured, but its JSON and tables_index.json carry an "ocr_warning", and the log warns. So
does a transcription that ends in a repetition loop (the last row again and again until GLM-OCR's token limit): the
loop is cut back to one copy before structuring (ocr_check.clean_plain_read), the _transcriptions file is kept as read.

When the structuring server fails a request (it crashed, restarts, or is unreachable: see server_gate.py), the
table processing halts until the server answers again, checked every 30 seconds, and the table is structured again
instead of failing.

A table that could not be structured ends up under tables/FAILED. The transcribe and structure
sub-stages skip tables they already have an output for.
"""

import json
import shutil
import time

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from logging import getLogger
from pathlib import Path
from PIL import Image

from src.processors.record_processor.data import Record, TableConfig

from .dates import has_year, parse_period
from src.processors.record_processor.utils.log_stage import in_stage

from .grid_read import GRID_MAX_NEW_TOKENS, GRID_OCR_PROMPT, rows_to_text, usable_grid
from .hierarchy import fix_hierarchy
from .merge import merge_reads
from .ocr_check import clean_plain_read, ocr_warning
from .table_cropper import TableCropper, looks_like_title
from .routing import STATEMENT_TITLE_WORDS, _has_word, classify_by_rules
from .server_gate import CHECK_TIMEOUT, MAX_ERRORS_WHILE_UP, ServerGate, is_server_error
from .sums import check_sums
from .vllm_client import classify_transcription, make_client, structure_transcription

logger = getLogger(__name__)

TABLE_OCR_PROMPT = "Transcribe all text in this table image, preserving line breaks between rows."
TITLE_OCR_PROMPT = "Transcribe the text in this image exactly as printed, including any numbers and punctuation."
OLD_NO_TITLE = "NO TITLE FOUND"  # what runs before 2026-12-01 wrote for a table without a title, now null


class TablePipeline:

    def __init__(self, table_config: TableConfig, glm_ocr):
        """ Args: glm_ocr (GLMOCREngine): GLM-OCR engine used to transcribe the table crops. """

        self.table_config = table_config
        self.glm_ocr = glm_ocr
        self.table_cropper = TableCropper(table_config)
        self._client = None
        # halts the structuring (and the transcription of new records) while the vLLM server is down
        self._server = ServerGate(lambda: self._client.with_options(max_retries=0, timeout=CHECK_TIMEOUT).models.list())

    # -- folders and files of one record --

    @staticmethod
    def tables_dir(record_folder: Path) -> Path:
        return record_folder / "tables"

    @staticmethod
    def crops_dir(record_folder: Path) -> Path:
        return record_folder / "tables" / "_crops"

    @staticmethod
    def transcriptions_dir(record_folder: Path) -> Path:
        return record_folder / "tables" / "_transcriptions"

    @staticmethod
    def failed_dir(record_folder: Path) -> Path:
        return record_folder / "tables" / "FAILED"

    @classmethod
    def load_crops(cls, record_folder: Path) -> list[dict]:
        """ The crops written by the crop sub-stage: 'stem', 'page' (1-based) and 'bbox' per table. """

        crops_path = cls.crops_dir(record_folder) / "crops.json"
        if not crops_path.exists():
            return []
        return json.loads(crops_path.read_text(encoding="utf-8"))

    @classmethod
    def table_json_paths(cls, record_folder: Path) -> list[Path]:
        return sorted(cls.tables_dir(record_folder).glob("*.json"))

    # -- sub-stages --

    @in_stage("tables.crop")
    def crop(self, record: Record, record_folder: Path, layout: list[list[dict]]) -> int:
        """ Crops every table (extended with a caption directly above it) from the pages of a record.

            Returns: Number of tables found.
        """

        crops, images = [], {}
        for idx, image in enumerate(record.images):
            regions = layout[idx]
            table_regions = [r for r in regions if r["label"] == self.table_config.table_class_name]
            caption_regions = [r for r in regions if r["label"] == self.table_config.caption_class_name]
            header_regions = [r for r in regions if r["label"] == self.table_config.header_class_name]
            text_regions = [r for r in regions if r["label"] == self.table_config.text_class_name]

            page_crops = self.table_cropper.build_crops(image, table_regions, caption_regions, header_regions, text_regions)
            if len(page_crops) < len(table_regions):
                logger.info(f"{record_folder.name} page {idx + 1}: {len(table_regions) - len(page_crops)} of "
                            f"{len(table_regions)} table box(es) dropped, they lie inside a bigger table")
            for n, crop in enumerate(page_crops):
                stem = f"page_{idx + 1:03d}_table_{n:02d}"
                crops.append({"stem": stem, "page": idx + 1, "bbox": [int(c) for c in crop["bbox"]], "title": crop["title"],
                              "title_candidates": [candidate["bbox"] for candidate in crop["title_candidates"]],
                              "heading_candidates": [candidate["bbox"] for candidate in crop["heading_candidates"]]})
                images[stem] = crop["image"]
                if crop["title_image"] is not None:
                    images[f"{stem}_title"] = crop["title_image"]
                for number, candidate in enumerate(crop["title_candidates"], start=1):
                    images[f"{stem}_title_candidate_{number}"] = candidate["image"]
                for number, candidate in enumerate(crop["heading_candidates"], start=1):
                    images[f"{stem}_heading_candidate_{number}"] = candidate["image"]

        # Other tables than last time means the pages changed, so nothing in the folder applies anymore
        crops_path = self.crops_dir(record_folder) / "crops.json"
        if crops_path.exists() and crops != self.load_crops(record_folder):
            shutil.rmtree(self.tables_dir(record_folder), ignore_errors=True)

        if crops:
            crops_dir = self.crops_dir(record_folder)
            crops_dir.mkdir(parents=True, exist_ok=True)
            for stem, image in images.items():
                image.save(crops_dir / f"{stem}.png")
            (crops_dir / "crops.json").write_text(json.dumps(crops, indent=2), encoding="utf-8")

        self.save_index(record_folder)
        return len(crops)

    def transcribe(self, record_folders: list[Path]) -> int:
        """ Transcribes every crop without a transcription yet via GLM-OCR, record by record: the statement headings
            and titles of its tables first, then the tables themselves.

            Returns: Number of crops transcribed.
        """

        progress = self._transcription_progress(record_folders)
        for record_folder in record_folders:
            self._transcribe_record(record_folder, progress)
        return progress["done"]

    def _transcription_progress(self, record_folders: list[Path]) -> dict:
        todo = total = titles = 0
        for record_folder in record_folders:
            for crop in self.load_crops(record_folder):
                total += 1
                todo += not (self.transcriptions_dir(record_folder) / f"{crop['stem']}.txt").exists()
                titles += not (self.transcriptions_dir(record_folder) / f"{crop['stem']}_title.json").exists()
        logger.info(f"{todo} table(s) to transcribe, {total - todo} already done; {titles} title(s) to read.")
        return {"todo": todo, "done": 0}

    @in_stage("tables.transcribe")
    def _transcribe_record(self, record_folder: Path, progress: dict) -> None:
        """ The statement headings, titles and table transcriptions of one record that are missing (see transcribe). """

        self.read_headings(record_folder)
        for crop in self.load_crops(record_folder):
            title_path = self.transcriptions_dir(record_folder) / f"{crop['stem']}_title.json"
            if not title_path.exists():
                title = self.transcribe_title(record_folder, crop)
                title_path.parent.mkdir(parents=True, exist_ok=True)
                title_path.write_text(json.dumps(title, ensure_ascii=False, indent=2), encoding="utf-8")
                source = f"from {title['label']}" if title["label"] else f"{len(crop.get('title_candidates') or [])} Text box(es) checked"
                logger.info(f"Title of {self._name(record_folder, crop)} ({source}): {title['text']}")

        # All tables of the record at once (in parallel against the GLM-OCR server)
        todo = [crop for crop in self.load_crops(record_folder)
                if not (self.transcriptions_dir(record_folder) / f"{crop['stem']}.txt").exists()]
        start = time.monotonic()
        images = [Image.open(self.crops_dir(record_folder) / f"{crop['stem']}.png").convert("RGB") for crop in todo]
        texts = self.glm_ocr.ocr_many(images, prompt=TABLE_OCR_PROMPT)
        for crop, text in zip(todo, texts):
            text_path = self.transcriptions_dir(record_folder) / f"{crop['stem']}.txt"
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(text + "\n", encoding="utf-8")
            if warning := ocr_warning(text):
                logger.warning(f"{self._name(record_folder, crop)}: {warning}")
            progress["done"] += 1
            count = f"{progress['done']}/{progress['todo']}" if progress.get("todo") is not None else progress["done"]
            logger.info(f"[{count}] Transcribed {self._name(record_folder, crop)} ({len(text)} characters)")
        if todo:
            logger.info(f"{record_folder.name}: {len(todo)} table(s) transcribed in {time.monotonic() - start:.1f}s")
        if self.table_config.grid_read:
            self._grid_read_record(record_folder)

    def _grid_read_record(self, record_folder: Path) -> None:
        """ The grid read ("Table Recognition:", see grid_read.py) of every table of one record without one yet, kept
            as GLM-OCR answered it in _transcriptions/<stem>.html, also when it is not usable (the structure sub-stage
            checks it), so a table is read only once. """

        todo = [crop for crop in self.load_crops(record_folder) if not self._grid_path(record_folder, crop).exists()]
        if not todo:
            return
        start = time.monotonic()
        images = [Image.open(self.crops_dir(record_folder) / f"{crop['stem']}.png").convert("RGB") for crop in todo]
        reads = self.glm_ocr.ocr_many(images, prompt=GRID_OCR_PROMPT, max_new_tokens=GRID_MAX_NEW_TOKENS, raw=True)
        for crop, image, read in zip(todo, images, reads):
            grid_path = self._grid_path(record_folder, crop)
            grid_path.parent.mkdir(parents=True, exist_ok=True)
            grid_path.write_text(read + "\n", encoding="utf-8")
            rows, problem = usable_grid(read, image.height)
            if problem:
                logger.warning(f"{self._name(record_folder, crop)}: {problem}, it is structured from the plain text only")
            else:
                logger.info(f"Grid read of {self._name(record_folder, crop)}: {len(rows)} row(s), "
                            f"{max(len(row) for row in rows)} column(s)")
        logger.info(f"{record_folder.name}: {len(todo)} grid read(s) in {time.monotonic() - start:.1f}s")

    def structure(self, record_folders: list[Path]) -> tuple[int, int]:
        """ Structures every transcription without a JSON yet via vLLM, several at once.

            Returns: Number of tables structured, and number of tables that failed.
        """

        tally = self._structuring_tally()
        todo = [item for record_folder in record_folders for item in self._structure_todo(record_folder, tally)]
        logger.info(
            f"{len(todo)} table(s) to structure, {tally['already_done']} already done. "
            f"(Up to {max(1, self.table_config.structuring_concurrency)} at once)"
        )
        with ThreadPoolExecutor(max_workers=max(1, self.table_config.structuring_concurrency)) as pool:
            for record_folder, crop, plain_text in todo:
                pool.submit(self._structure_one, record_folder, crop, plain_text, tally)

        for record_folder in record_folders:
            self.save_index(record_folder)
        return tally["structured"], tally["failed"]

    def transcribe_and_structure(self, record_folders: list[Path],
                                 on_step: Callable[[str, str], None] | None = None) -> tuple[int, int, int]:
        """ The transcribe and structure sub-stages at the same time: as soon as a record's tables are transcribed
            (GLM-OCR, on this machine's GPU) they are handed to the structuring pool (vLLM, up to
            structuring_concurrency at once), while GLM-OCR goes on with the next record. The two use different
            hardware, so run one after the other one of them is always idle.

            Returns: Number of tables transcribed, structured, and failed.
        """

        if on_step:
            on_step("transcribe", "start")
            on_step("structure", "start")
        progress = self._transcription_progress(record_folders)
        tally = self._structuring_tally()
        logger.info(f"Structuring each record's tables as soon as they are transcribed "
                    f"(up to {max(1, self.table_config.structuring_concurrency)} at once)")
        with ThreadPoolExecutor(max_workers=max(1, self.table_config.structuring_concurrency)) as pool:
            for record_folder in record_folders:
                self._server.wait()  # no new record while the structuring server is down
                self._transcribe_record(record_folder, progress)
                for item in self._structure_todo(record_folder, tally):
                    pool.submit(self._structure_one, *item, tally)
            logger.info(f"Table transcription finished. (Tables transcribed: {progress['done']}), "
                        f"waiting for the structuring of the last tables")
            if on_step:
                on_step("transcribe", "done")
        for record_folder in record_folders:
            self.save_index(record_folder)
        if on_step:
            on_step("structure", "done")
        return progress["done"], tally["structured"], tally["failed"]

    @staticmethod
    def _structuring_tally() -> dict:
        return {"structured": 0, "failed": 0, "already_done": 0, "finished": 0, "start": time.monotonic(), "lock": Lock()}

    def _structure_todo(self, record_folder: Path, tally: dict) -> list[tuple[Path, dict, str]]:
        """ The tables of one record that still need structuring, as (record_folder, crop, plain_text). Tables with a
            JSON already count as done, tables without a transcription as failed. """

        todo = []
        for crop in self.load_crops(record_folder):
            json_path = self.tables_dir(record_folder) / f"{crop['stem']}.json"
            if json_path.exists():
                structured = json.loads(json_path.read_text(encoding="utf-8")).get("structured") or {}
                self._place_image_copy(record_folder, crop, structured)
                tally["already_done"] += 1
                continue

            text_path = self.transcriptions_dir(record_folder) / f"{crop['stem']}.txt"
            if not text_path.exists():
                self._mark_failed(record_folder, crop, "No transcription found - run the OCR TRANSCRIPTION sub-stage first.")
                logger.error(f"No transcription found for {self._name(record_folder, crop)}, run the OCR TRANSCRIPTION sub-stage first.")
                tally["failed"] += 1
                continue

            todo.append((record_folder, crop, text_path.read_text(encoding="utf-8").strip()))
        if todo and self._client is None:
            self._client = make_client(self.table_config.vllm_base_url)
        return todo

    @in_stage("tables.structure")
    def _structure_one(self, record_folder: Path, crop: dict, plain_text: str, tally: dict) -> None:
        """ Routes and structures one table and writes its JSON (or marks it failed). Runs in the structuring pool;
            TALLY (shared by the pool, under its lock) counts what happened. """

        read_text = plain_text
        plain_text, _ = clean_plain_read(plain_text)  # the loop it cuts is logged with the ocr_warning below
        name = self._name(record_folder, crop)
        errors_while_up = 0
        while True:
            self._server.wait()
            try:
                grid = self.load_grid(record_folder, crop)
                structured, table_kind, structuring = self._route_and_structure(record_folder, crop, plain_text, grid)
                error = None
                break
            except Exception as e:
                error = e
                if not is_server_error(e):
                    break
                # the server's fault: wait until it answers again, then structure this table again
                if not self._server.halt_until_up(name, e):
                    errors_while_up += 1
                    if errors_while_up >= MAX_ERRORS_WHILE_UP:
                        break
                logger.warning(f"{name}: structured again after the server error")
        if error is not None:
            e = error
            with tally["lock"]:
                tally["finished"] += 1
                tally["failed"] += 1
                finished = tally["finished"]
            raw_content = getattr(e, "raw_content", None)
            logger.error(
                f"[{finished}] Structuring failed for table {crop['stem']} of record {record_folder} "
                f"(model {self.table_config.vllm_model} at {self.table_config.vllm_base_url}): {type(e).__name__}: {e}"
                + (f"\nRaw model output:\n{raw_content}" if raw_content else ""),
                exc_info=e,
            )
            self._mark_failed(record_folder, crop, f"{type(e).__name__}: {e}", raw_content)
            return

        try:
            structured, hierarchy_fixes, used_grid = self._check_structured(
                record_folder, crop, structured, table_kind, structuring, plain_text)
            if not used_grid:
                grid = None  # the answer came without it (the retry of a failed answer)
            title = self.load_title(record_folder, crop)
            if title:
                # The model fills the title from the caption in the crop only, the other titles lie outside it
                for part in ("shareholder_register", "generic_table"):
                    if isinstance(structured.get(part), dict) and not structured[part].get("title"):
                        structured[part]["title"] = title["text"]
            warning = ocr_warning(read_text)
            if warning:
                logger.warning(f"{self._name(record_folder, crop)}: structured anyway, but its transcription has a problem: {warning}")
            json_path = self.tables_dir(record_folder) / f"{crop['stem']}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "page": crop["page"],
                    "bbox": crop["bbox"],
                    "record": self.load_record_header(record_folder),
                    "title": title,
                    "statement_heading": self.load_heading(record_folder, crop),
                    "ocr_warning": warning,
                    "table_kind": table_kind,
                    "plain_text": plain_text,
                    "grid_text": rows_to_text(grid) if grid else None,
                    "structuring": structuring,
                    "structured": structured,
                    "hierarchy_fixes": hierarchy_fixes,
                }, f, ensure_ascii=False, indent=2)

            self._place_image_copy(record_folder, crop, structured)
            self._clear_failed(record_folder, crop)
        except Exception as e:
            with tally["lock"]:
                tally["finished"] += 1
                tally["failed"] += 1
            logger.error(f"Writing the structured table {self._name(record_folder, crop)} failed: {type(e).__name__}: {e}", exc_info=e)
            return

        with tally["lock"]:
            tally["finished"] += 1
            tally["structured"] += 1
            finished = tally["finished"]
        logger.info(
            f"[{finished}] Structured {self._name(record_folder, crop)} as "
            f"{table_kind['kind'].replace('_', ' ')} (by {table_kind['by']}: {table_kind['reason']}; "
            f"{time.monotonic() - tally['start']:.0f}s since start)"
        )

    @in_stage("tables.parse")
    def parse(self, record_folders: list[Path]) -> int:
        """ Applies the text and numerical rules to every structured shareholder register, in place.

            Returns: Number of tables the rules were applied to.
        """

        # Imported here, the rules pull in spaCy and text2num which the other sub-stages do not need
        from .parsing import numerical_rules, text_rules

        json_paths = [path for record_folder in record_folders for path in self.table_json_paths(record_folder)]
        logger.info(f"{len(json_paths)} structured table(s) to check for rule parsing.")

        parsed = 0
        for number, json_path in enumerate(json_paths, start=1):
            name = f"{json_path.parent.parent.name}/{json_path.stem}"
            data = json.loads(json_path.read_text(encoding="utf-8"))
            table = data.get("structured") or {}
            if not table.get("is_shareholder_register"):
                logger.info(f"[{number}/{len(json_paths)}] Skipped {name} (not a shareholder register)")
                continue

            start = time.monotonic()
            try:
                text_rules.apply_rules(table)
                numerical_rules.apply_rules(table)
            except Exception as e:
                logger.error(
                    f"[{number}/{len(json_paths)}] Rule parsing failed for {json_path}, the table is left unparsed: "
                    f"{type(e).__name__}: {e}", exc_info=True,
                )
                continue

            json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            entries = len((table.get("shareholder_register") or {}).get("entries") or [])
            logger.info(f"[{number}/{len(json_paths)}] Parsed {name} ({entries} entries, {time.monotonic() - start:.1f}s)")
            parsed += 1

        return parsed

    @in_stage("tables.excel")
    def excel(self, record_folders: list[Path]) -> int:
        """ Writes an .xlsx and a flat .csv next to every structured table JSON.

            Returns: Number of tables exported.
        """

        from .parsing.excel_export import convert_table

        json_paths = [path for record_folder in record_folders for path in self.table_json_paths(record_folder)]
        logger.info(f"{len(json_paths)} structured table(s) to export.")

        exported = 0
        for number, json_path in enumerate(json_paths, start=1):
            table = json.loads(json_path.read_text(encoding="utf-8")).get("structured") or {}
            try:
                convert_table(table, json_path)
            except Exception as e:
                logger.error(f"[{number}/{len(json_paths)}] Excel export failed for {json_path}: {type(e).__name__}: {e}", exc_info=True)
                continue
            logger.info(f"[{number}/{len(json_paths)}] Exported {json_path.parent.parent.name}/{json_path.stem} (.xlsx + .csv)")
            exported += 1

        return exported

    # -- helpers --

    def _route_and_structure(self, record_folder: Path, crop: dict, plain_text: str,
                             grid: list[list[str]] | None = None) -> tuple[dict, dict, dict]:
        """ Decides the kind of a table (routing.classify_by_rules, else the model) and structures it with the
            prompt and schema of that kind, from PLAIN_TEXT and, when there is a usable one, the cells of its grid
            read GRID: for a financial statement merged into one table when the grid can lead (merge.py), else next
            to each other. Returns the structured table, {"kind", "by" (rules or model), "reason"} and how it was
            structured ({"grid_problems", "corrections", "merged_text"}, see _check_structured for the rest). Runs
            in the structuring thread pool. """

        title = self.load_title(record_folder, crop)
        kind, reason = classify_by_rules(title["text"] if title else None, plain_text)
        name = f"{record_folder.name}/{crop['stem']}"
        model = self.table_config.vllm_model
        if kind is None:
            kind = classify_transcription(self._client, model, plain_text, title["text"] if title else None, name)
            table_kind = {"kind": kind, "by": "model", "reason": reason}
        else:
            table_kind = {"kind": kind, "by": "rules", "reason": reason}
        grid_text = rows_to_text(grid) if grid else None
        structuring = {"grid_problems": [], "corrections": [], "merged_text": None}
        cells_text, problems = None, None
        if kind == "financial_statement" and grid:
            merged = merge_reads(grid, plain_text)
            structuring["grid_problems"] = merged.problems
            if merged.usable:
                cells_text = structuring["merged_text"] = merged.text()
                structuring["corrections"] = merged.corrections
            else:
                problems = merged.problems
                logger.info(f"{name}: the grid read can't lead ({'; '.join(problems)}), structured from the plain text")
        structured = structure_transcription(self._client, model, plain_text, name, kind, grid_text,
                                             cells_text=cells_text, grid_problems=problems)
        return structured, table_kind, structuring

    def _check_structured(self, record_folder: Path, crop: dict, structured: dict, table_kind: dict,
                          structuring: dict, plain_text: str) -> tuple[dict, list, bool]:
        """ The hierarchy of a generic table checked and repaired (hierarchy.py), and a financial statement's sums
            checked (sums.py). Fills in STRUCTURING: "input" (what the answer came from: cells, text_and_grid or
            text) and "sum_check" (null for other tables). Returns the structured table, its hierarchy fixes and
            whether the answer came with the grid read. """

        name = self._name(record_folder, crop)
        structured.pop("plain_text", None)  # stored next to it instead
        used_grid = structured.pop("grid_used", True)
        structuring["input"] = structured.pop("input", None)
        structuring["sum_check"] = None
        hierarchy_fixes = []
        if not isinstance(structured.get("generic_table"), dict):
            return structured, hierarchy_fixes, used_grid

        # the text the amounts were taken from, to tell a printed subtotal from an invented one
        text = structuring["merged_text"] if structuring["input"] == "cells" else plain_text
        rows, hierarchy_fixes = fix_hierarchy(structured["generic_table"].get("rows") or [], text)
        structured["generic_table"]["rows"] = rows
        if hierarchy_fixes:
            logger.info(f"{name}: {len(hierarchy_fixes)} hierarchy fix(es): "
                        + "; ".join(f"row {fix['row']} {fix['field']}: {fix['rule']}" for fix in hierarchy_fixes))
        if table_kind["kind"] == "financial_statement":
            sums = structuring["sum_check"] = check_sums(rows)
            if sums["result"] == "fail":
                logger.info(f"{name}: does not add up ({sums['reason']})")
        return structured, hierarchy_fixes, used_grid

    def transcribe_title(self, record_folder: Path, crop: dict) -> dict:
        """ The title of a table, in three steps:
            1. its Caption, else the Section-header before it (found by the crop sub-stage): read with GLM-OCR
            2. else the Text boxes above it (nearest first): the first one that reads as a title (looks_like_title,
               e.g. "ACTIF.") is it
            3. else no title: text None (null in the JSON)
            Returns {"text", "label" (Caption, Section-header, Text or None), "bbox" (page pixels, or None)}. """

        def read(name: str) -> str:
            image = Image.open(self.crops_dir(record_folder) / f"{crop['stem']}_{name}.png").convert("RGB")
            return " ".join(self.glm_ocr.ocr(image, prompt=TITLE_OCR_PROMPT).split())

        if crop.get("title"):
            return {"text": read("title"), **crop["title"]}
        config = self.table_config
        for number, bbox in enumerate(crop.get("title_candidates") or [], start=1):
            text = read(f"title_candidate_{number}")
            if looks_like_title(text, config.title_words, config.title_text_max_words):
                return {"text": text, "label": config.text_class_name, "bbox": bbox}
        return {"text": None, "label": None, "bbox": None}

    def read_headings(self, record_folder: Path) -> None:
        """ The statement heading of every table of a record without one yet, from the Section-headers above it (found
            by the crop sub-stage), nearest first. The nearest one decides:
            - it has a year ("Bilan au 31 décembre 1911"): that is the heading
            - it is a statement heading without a year ("Profits et pertes.", "Répartition des bénéfices."): that is
              the heading, its date and year come from the nearest heading with a year further up, else from the
              table before it ("date_from" says which)
            - it is something else (an act's title, "Procès-verbal d'assemblée ..."): no heading
            - there is none (a Passif or Crédit that starts a new column or page): the heading of the table before it
              in reading order (page by page, left column top to bottom, then right), "from" names that table
            Dates and years are parsed with dates.parse_period. Written to _transcriptions/<stem>_heading.json as
            {"text", "label", "bbox", "year", "date", "from", "date_from"}, all null when there is none. Every
            Section-header is read once, also when several tables share it. """

        crops = self.load_crops(record_folder)
        paths = {crop["stem"]: self.transcriptions_dir(record_folder) / f"{crop['stem']}_heading.json" for crop in crops}
        if all(path.exists() for path in paths.values()):
            return

        read: dict[tuple, str] = {}

        def candidates(crop: dict) -> list[tuple[str, list]]:
            found = []
            for number, bbox in enumerate(crop.get("heading_candidates") or [], start=1):
                key = (crop["page"], tuple(bbox))
                if key not in read:
                    image = Image.open(self.crops_dir(record_folder) / f"{crop['stem']}_heading_candidate_{number}.png").convert("RGB")
                    read[key] = " ".join(self.glm_ocr.ocr(image, prompt=TITLE_OCR_PROMPT).split())
                found.append((read[key], bbox))
            return found

        label = self.table_config.header_class_name
        headings: dict[str, dict | None] = {}
        inherit, need_date = set(), set()
        for crop in crops:
            found = candidates(crop)
            headings[crop["stem"]] = None
            if not found:
                inherit.add(crop["stem"])
                continue
            text, bbox = found[0]
            if has_year(text):
                headings[crop["stem"]] = {"text": text, "label": label, "bbox": bbox, **parse_period(text),
                                          "from": "page", "date_from": None}
            elif _has_word(text, STATEMENT_TITLE_WORDS):
                dated = next((other for other, _ in found[1:] if has_year(other)), None)
                headings[crop["stem"]] = {"text": text, "label": label, "bbox": bbox, **parse_period(dated),
                                          "from": "page", "date_from": dated}
                if dated is None:
                    need_date.add(crop["stem"])

        # The table before each table in reading order: page by page, the left column top to bottom, then the right
        # one; the first table of a page follows the last one of the page before (a statement can go on over a page)
        widths = {page: Image.open(record_folder / f"page_{page:03d}.jpg").width for page in {crop["page"] for crop in crops}}
        in_order = sorted(crops, key=lambda crop: (crop["page"], (crop["bbox"][0] + crop["bbox"][2]) / 2 > widths[crop["page"]] / 2,
                                                   crop["bbox"][1]))
        before_of = {crop["stem"]: before["stem"] for before, crop in zip(in_order, in_order[1:])}
        for crop in in_order:
            before = headings.get(before_of.get(crop["stem"]))
            if crop["stem"] in inherit and before:
                headings[crop["stem"]] = {**before, "from": before_of[crop["stem"]]}
            elif crop["stem"] in need_date and before and before.get("year"):
                headings[crop["stem"]].update(year=before["year"], date=before["date"], date_from=before_of[crop["stem"]])

        empty = {"text": None, "label": None, "bbox": None, "year": None, "date": None, "from": None, "date_from": None}
        for crop in crops:
            heading = headings[crop["stem"]] or empty
            paths[crop["stem"]].parent.mkdir(parents=True, exist_ok=True)
            paths[crop["stem"]].write_text(json.dumps(heading, ensure_ascii=False, indent=2), encoding="utf-8")
            if heading["text"]:
                source = "" if heading["from"] == "page" else f", heading from {heading['from']}"
                source += f", date from {heading['date_from']!r}" if heading["date_from"] else ""
                logger.info(f"Statement heading of {self._name(record_folder, crop)}: {heading['text']} "
                            f"(year {heading['year']}, date {heading['date']}{source})")

    @staticmethod
    def load_record_header(record_folder: Path) -> dict | None:
        """ The header of the record a table belongs to, from its record_meta.json: {"id", "internal_number"
            (e.g. "4658."), "title" (e.g. "« Nafta », Société anonyme pour l'Exploitation du Pétrole, à Anvers."),
            "bbox", "page" (always the record's first page)}. None for a record without a detected header: the pages
            before the first one (TITLE_PAGES), and every page of a --tables-only run, which doesn't split records. """

        meta_path = record_folder / "record_meta.json"
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("start_header_bbox"):
            return None
        return {"id": meta.get("record_id"), "internal_number": meta.get("internal_record_number") or None,
                "title": meta.get("record_title") or None, "bbox": meta["start_header_bbox"], "page": 1}

    @classmethod
    def load_heading(cls, record_folder: Path, crop: dict) -> dict | None:
        """ The statement heading of a table from the transcribe sub-stage (see read_headings), None when not read yet. """

        path = cls.transcriptions_dir(record_folder) / f"{crop['stem']}_heading.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    @classmethod
    def load_title(cls, record_folder: Path, crop: dict) -> dict | None:
        """ The title of a table from the transcribe sub-stage (see transcribe_title), None when it is not read yet. """

        title_path = cls.transcriptions_dir(record_folder) / f"{crop['stem']}_title.json"
        if not title_path.exists():
            return None
        title = json.loads(title_path.read_text(encoding="utf-8"))
        if title.get("text") == OLD_NO_TITLE:
            title["text"] = None
        return title

    @classmethod
    def _grid_path(cls, record_folder: Path, crop: dict) -> Path:
        return cls.transcriptions_dir(record_folder) / f"{crop['stem']}.html"

    @classmethod
    def load_grid(cls, record_folder: Path, crop: dict) -> list[list[str]] | None:
        """ The cells per row of a table's grid read (see _grid_read_record), None when there is none or it is not
            usable (no table, one cell, a repetition loop: see grid_read.usable_grid). """

        grid_path = cls._grid_path(record_folder, crop)
        if not grid_path.exists():
            return None
        with Image.open(cls.crops_dir(record_folder) / f"{crop['stem']}.png") as image:
            height = image.height
        return usable_grid(grid_path.read_text(encoding="utf-8"), height)[0]

    @staticmethod
    def _name(record_folder: Path, crop: dict) -> str:
        return f"{record_folder.name}/{crop['stem']}"

    def _place_image_copy(self, record_folder: Path, crop: dict, structured: dict) -> None:
        """ Puts the crop next to its JSON, with focus_shareholders only for shareholder registers. """

        image_path = self.tables_dir(record_folder) / f"{crop['stem']}.png"
        if self.table_config.focus_shareholders and not structured.get("is_shareholder_register"):
            image_path.unlink(missing_ok=True)
        elif not image_path.exists():
            shutil.copy2(self.crops_dir(record_folder) / f"{crop['stem']}.png", image_path)

    def _mark_failed(self, record_folder: Path, crop: dict, error: str, raw_content: str | None = None) -> None:
        failed_dir = self.failed_dir(record_folder)
        failed_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.crops_dir(record_folder) / f"{crop['stem']}.png", failed_dir / f"{crop['stem']}.png")
        (failed_dir / f"{crop['stem']}.txt").write_text(error, encoding="utf-8")
        if raw_content:
            (failed_dir / f"{crop['stem']}.raw.txt").write_text(raw_content, encoding="utf-8")

    def _clear_failed(self, record_folder: Path, crop: dict) -> None:
        for suffix in (".png", ".txt", ".raw.txt"):
            (self.failed_dir(record_folder) / f"{crop['stem']}{suffix}").unlink(missing_ok=True)

    @classmethod
    def save_index(cls, record_folder: Path) -> None:
        """ Writes tables_index.json: one pointer entry per table, as stored under "tables" in
            ocr_data.json and used for the CSV counts. Built from what is on disk, so it is
            right whichever sub-stages ran. """

        index = []
        for crop in cls.load_crops(record_folder):
            stem = crop["stem"]
            json_path = cls.tables_dir(record_folder) / f"{stem}.json"
            error_path = cls.failed_dir(record_folder) / f"{stem}.txt"

            error = None
            crop_file = f"tables/_crops/{stem}.png"
            if json_path.exists():
                if (cls.tables_dir(record_folder) / f"{stem}.png").exists():
                    crop_file = f"tables/{stem}.png"
            elif error_path.exists():
                error = error_path.read_text(encoding="utf-8")
                crop_file = f"tables/FAILED/{stem}.png"

            title = cls.load_title(record_folder, crop)
            text_path = cls.transcriptions_dir(record_folder) / f"{stem}.txt"
            warning = ocr_warning(text_path.read_text(encoding="utf-8")) if text_path.exists() else None
            index.append({
                "page": crop["page"],
                "bbox": crop["bbox"],
                "record_title": (cls.load_record_header(record_folder) or {}).get("title"),
                "title": title["text"] if title else None,
                "statement_heading": (cls.load_heading(record_folder, crop) or {}).get("text"),
                "year": (cls.load_heading(record_folder, crop) or {}).get("year"),
                "date": (cls.load_heading(record_folder, crop) or {}).get("date"),
                "ocr_warning": warning,
                "crop_file": crop_file,
                "json_file": f"tables/{stem}.json" if json_path.exists() else None,
                "error": error,
            })

        with open(record_folder / "tables_index.json", 'w', encoding='utf-8') as f:
            json.dump(index, f, ensure_ascii=False, indent=2)
