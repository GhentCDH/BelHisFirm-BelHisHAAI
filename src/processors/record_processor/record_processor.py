from pathlib import Path

from collections.abc import Callable

from src.processors.record_processor.data import ConfigParameter, TableConfig, TABLE_STEPS, DEFAULT_TABLE_STEPS

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from src.processors.record_processor.pipeline import IOManager, RecordManager
from src.processors.record_processor.utils import GPUController
from src.processors.record_processor.utils.log_stage import stage

from logging import getLogger
logger = getLogger(__name__)

class RecordProcessor:

    def __init__(self, skip_ocr: bool = False, skip_tables: bool = False,
                 yolo_model_path: str = "model/best.pt",
                 vllm_base_url: str = "http://localhost:8000/v1", vllm_model: str = "qwen3.6-35b-nvfp4",
                 table_steps: list[str] | None = None, glm_checkpoint: str | None = None,
                 structuring_concurrency: int = 8, focus_shareholders: bool = False,
                 correct_bbox: bool = True, missing_bbox: bool = True, output_layout: bool = False,
                 glm_url: str | None = "http://localhost:8100/v1", grid_read: bool = True):

        # Labels to exclude from OCR output (add more labels here as needed)
        ocr_excluded_labels = {"Table", "Picture", "Formula", "Caption"}

        # Labels that qualify a detected region as a record-divider header
        header_candidate_labels = {"Section-header", "Title"}

        self.config = ConfigParameter(50, 0.85, 0.4, 200, 300, skip_ocr, ocr_excluded_labels, header_candidate_labels,
                                      correct_bbox=correct_bbox, missing_bbox=missing_bbox)
        self.table_config = TableConfig(
            skip_tables=skip_tables, vllm_base_url=vllm_base_url, vllm_model=vllm_model,
            # Always in pipeline order, whatever order they were given in
            steps=[step for step in TABLE_STEPS if step in (DEFAULT_TABLE_STEPS if table_steps is None else table_steps)],
            glm_checkpoint=glm_checkpoint, glm_url=glm_url, structuring_concurrency=structuring_concurrency,
            focus_shareholders=focus_shareholders, grid_read=grid_read,
        )

        on_off = lambda flag: "on" if flag else "off"
        logger.info(f"Layout fixes: correct-bbox {on_off(correct_bbox)} (extend boxes with the text that belongs to them), "
                    f"missing-bbox {on_off(missing_bbox)} (add Text regions for text outside every box)")

        # Draw the layout of every page into a layout/ folder of its record, to check it by eye
        self.output_layout = output_layout
        if output_layout:
            logger.info(f"Layout images: on, in the {IOManager.LAYOUT_IMAGES_DIR}/ folder of every record "
                        f"(with --stage text: layout.jpg next to the paragraphs of every page)")

        self.yolo_model_path = Path(yolo_model_path)
        self.record_manager = RecordManager(self.config, yolo_model_path, self.table_config)

    def run(self, input_path: Path, output_path: Path):
        self.run_records(input_path, output_path)
        self.run_tables(output_path)
        self.run_ocr(output_path)

        GPUController.clear_gpu_memory()
        logger.info("Pipeline finished, GPU memory cleared.")

    def run_records(self, input_path: Path, output_path: Path, skip_pages: int = 0, sample: int = 0,
                    on_record: Callable | None = None):
        """ Stage 1: split pages into records and write each record's page images and metadata.

            Args: skip_pages: Start after this many pages (in sorted order).
            Args: sample: Only process this many pages from there on, consecutive ones since records span pages
                (0 = all the rest).
            Args: on_record: Called with (record, record_folder) as soon as a record is saved, its pages still in memory.
        """

        image_paths = self._select_pages(input_path, skip_pages, sample)
        fingerprint = self._layout_fingerprint()
        record_count = 0

        # Saved one by one as they are completed, all pages of a volume do not fit in memory at once
        for record in self.record_manager.iter_records(image_paths):
            record_count += 1
            record_folder = output_path / IOManager.generate_folder_name(record)
            IOManager.save_record_images(record, record_folder)
            IOManager.save_record_meta(record, record_folder)
            # Already detected while splitting, so the tables and OCR stages do not detect it again
            IOManager.save_layout(record_folder, record.layout, fingerprint)
            if self.output_layout:
                self._save_layout_images(record, record_folder, record.layout)
            if on_record:
                on_record(record, record_folder)

        GPUController.clear_gpu_memory()
        logger.info(f"Records stage finished. (Count: {record_count})")

    def can_overlap_tables(self, stages: list[str]) -> bool:
        """ Whether run_records_and_tables applies: the records and tables stages both run, with the crop, transcribe
            and structure sub-stages. """

        return ("records" in stages and "tables" in stages and not self.table_config.skip_tables
                and {"crop", "transcribe", "structure"} <= set(self.table_config.steps))

    def run_records_and_tables(self, input_path: Path, output_path: Path, run_ocr: bool, skip_pages: int = 0,
                               sample: int = 0, announce: Callable[[str, str], None] | None = None):
        """ The records and tables stages (and the OCR stage when RUN_OCR) at the same time, as one run:
            - every record's tables are cropped and transcribed (GLM-OCR, local GPU) as soon as the record is split off,
              and then handed to the structuring pool (vLLM, up to structuring_concurrency at once)
            - the OCR stage runs as soon as all records are split, while vLLM structures the last tables
            - then the table summaries in ocr_data.json and records_index.csv are refreshed, and parse (when asked
              for) and excel run
            Record splitting, transcription and body OCR use this machine's GPU, structuring the vLLM server: one
            after the other one of them is always idle. ANNOUNCE (stage key, "start" | "done") marks every stage and
            table sub-stage, they overlap now.
        """

        announce = announce or (lambda stage, event: None)
        table_pipeline = self.record_manager.table_pipeline
        for key in ("records", "tables", "tables.crop", "tables.transcribe", "tables.structure"):
            announce(key, "start")

        progress = {"todo": None, "done": 0}
        tally = table_pipeline._structuring_tally()
        found = 0
        concurrency = max(1, self.table_config.structuring_concurrency)
        with stage("tables"):
            logger.info(f"Tables run with the records: every record's tables are transcribed as soon as it is split "
                        f"off, and structured (up to {concurrency} at once) while the next records are read")
        with ThreadPoolExecutor(max_workers=concurrency) as pool:

            def on_record(record, record_folder: Path) -> None:
                nonlocal found
                tables = table_pipeline.crop(record, record_folder, record.layout)
                found += tables
                if tables:
                    table_pipeline._transcribe_record(record_folder, progress)
                    for item in table_pipeline._structure_todo(record_folder, tally):
                        pool.submit(table_pipeline._structure_one, *item, tally)

            with stage("records"):
                self.run_records(input_path, output_path, skip_pages=skip_pages, sample=sample, on_record=on_record)
            with stage("tables"):
                logger.info(f"Table detection finished. (Tables found: {found})")
                logger.info(f"Table transcription finished. (Tables transcribed: {progress['done']})")
            for key in ("records", "tables.crop", "tables.transcribe"):
                announce(key, "done")

            if run_ocr:
                announce("ocr", "start")
                with stage("ocr"):
                    logger.info("OCR stage starts while the last tables are being structured")
                    self.run_ocr(output_path)
                announce("ocr", "done")
            logger.info("Waiting for the structuring of the last tables")

        record_folders = IOManager.find_record_folders(output_path)
        with stage("tables.structure"):
            for record_folder in record_folders:
                table_pipeline.save_index(record_folder)
                IOManager.refresh_tables_summary(record_folder, output_path)
            logger.info(f"Table structuring finished. (Tables structured: {tally['structured']})")
            if tally["failed"]:
                logger.error(f"{tally['failed']} table(s) failed structuring, see the FAILED folder of their record.")
        announce("tables.structure", "done")

        rest = [step for step in self.table_config.steps if step not in ("crop", "transcribe", "structure")]
        with stage("tables"):
            self.run_tables(output_path, on_step=lambda step, event: announce(f"tables.{step}", event), steps=rest)
        announce("tables", "done")

    def run_text(self, input_path: Path, output_path: Path, skip_pages: int = 0, sample: int = 0):
        """ Text only, instead of the stages: per page the layout (with the layout fixes) and the OCR of its text
            boxes, every paragraph (layout region) in its own file in <output>/<page name>/ (see
            IOManager.save_paragraphs), and with output_layout the drawing of the layout as layout.jpg next to it.
            No records, no header reading, no tables, no JSON, PDF or CSV export. Tables, pictures, formulas and
            captions are skipped, as in the OCR stage.

            Args: skip_pages, sample: Which pages, as in run_records.
        """

        from src.processors.record_processor.pipeline.layout_drawing import draw_layout, uncovered_heat

        image_paths = self._select_pages(input_path, skip_pages, sample)
        analyzer, reader = self.record_manager.vision_analyzer, self.record_manager.ocr_processor
        written = 0
        for number, image_path in enumerate(image_paths, start=1):
            image = RecordManager.open_page(image_path)
            if image is None:
                continue
            logger.info(f"Text of page {number}/{len(image_paths)}: {image_path.name}")
            regions = analyzer.detect_layout(image)
            text_regions = [region for region in regions if region["label"] not in self.config.ocr_excluded_labels]
            blocks = reader.process_text_blocks(image, text_regions)["blocks"]
            folder = output_path / image_path.stem
            count = IOManager.save_paragraphs(folder, image, blocks, padding=reader.BLOCK_PADDING)
            written += count
            if self.output_layout:
                page = np.array(image.convert("RGB"))
                drawing = draw_layout(page, regions, analyzer.yolo_model.names, uncovered_heat(page, regions))
                Image.fromarray(drawing).save(folder / "layout.jpg", quality=85)
            skipped = len(regions) - len(text_regions)
            logger.info(f"  {count} paragraph file(s) in {folder}" + (f", {skipped} table/picture/formula/caption region(s) skipped" if skipped else ""))
            GPUController.clear_gpu_memory()

        logger.info(f"Text output finished. (Pages: {len(image_paths)}, paragraphs: {written})")

    def run_tables_only(self, input_path: Path, output_path: Path, skip_pages: int = 0, sample: int = 0,
                        on_step: Callable[[str, str], None] | None = None):
        """ Tables only, instead of the stages: per page the layout, and every page with a table becomes a one-page
            record folder <output>/<page name>/ (page image, layout.json, record_meta.json, with output_layout its
            layout drawing), on which the table sub-stages of TableConfig.steps then run as in run_tables (tables
            with the caption above them, transcription, structuring, parsing, Excel). No record splitting, no header
            reading, no body OCR, no PDF or CSV. Pages without a table are skipped.

            Args: skip_pages, sample: Which pages, as in run_records.
            Args: on_step: As in run_tables.
        """

        image_paths = self._select_pages(input_path, skip_pages, sample)
        analyzer = self.record_manager.vision_analyzer
        fingerprint = self._layout_fingerprint()
        with_tables = 0
        for number, image_path in enumerate(image_paths, start=1):
            image = RecordManager.open_page(image_path)
            if image is None:
                continue
            regions = analyzer.detect_layout(image)
            tables = sum(1 for region in regions if region["label"] == self.table_config.table_class_name)
            captions = sum(1 for region in regions if region["label"] == self.table_config.caption_class_name)
            logger.info(f"Tables of page {number}/{len(image_paths)}: {image_path.name}: {tables} table(s), {captions} caption(s)")
            if not tables:
                continue

            with_tables += 1
            record = RecordManager.create_new_record(image, number - 1, record_title=image_path.stem)
            record_folder = output_path / image_path.stem
            IOManager.save_record_images(record, record_folder)
            IOManager.save_record_meta(record, record_folder)
            IOManager.save_layout(record_folder, [regions], fingerprint)
            if self.output_layout:
                self._save_layout_images(record, record_folder, [regions])

        logger.info(f"Pages with tables: {with_tables} of {len(image_paths)}, each a record folder in {output_path}")
        GPUController.clear_gpu_memory()
        self.run_tables(output_path, on_step=on_step)

    @staticmethod
    def _select_pages(input_path: Path, skip_pages: int, sample: int) -> list[Path]:
        """ The page images of INPUT_PATH in sorted order, after the first SKIP_PAGES, at most SAMPLE (0 = all). """

        image_paths = IOManager.collect_image_files(input_path)
        found = len(image_paths)
        image_paths = image_paths[skip_pages:skip_pages + sample if sample else None]
        if skip_pages or sample:
            if image_paths:
                logger.info(f"Processing {len(image_paths)} of {found} page(s): page {skip_pages + 1} to "
                            f"{skip_pages + len(image_paths)} ({image_paths[0].name} to {image_paths[-1].name})")
            else:
                logger.warning(f"No pages left to process: --skip-pages {skip_pages} skips all {found} page(s)")
        return image_paths

    def _layout_fingerprint(self) -> dict:
        """ What a cached layout.json has to match to be reused: the weights and the layout fixes it was made with. """

        return {**IOManager.weights_fingerprint(self.yolo_model_path),
                "correct_bbox": self.config.correct_bbox, "missing_bbox": self.config.missing_bbox}

    def _layout_for(self, record, record_folder: Path) -> list[list[dict]]:
        """ Layout regions for every page of a record, as saved by the records stage. Only detected here for
            record folders without a usable layout.json (older runs, other weights or other layout fixes). """

        fingerprint = self._layout_fingerprint()
        layout = IOManager.load_layout(record_folder, fingerprint, len(record.images))

        redetected = layout is None
        if redetected:
            logger.info(f"No layout.json for these weights and layout fixes in {record_folder.name}, detecting the layout again")
            layout = self.record_manager.detect_layout(record)
            IOManager.save_layout(record_folder, layout, fingerprint)

        # Drawn again when the layout changed, or for a record from a run without --output-layout
        if self.output_layout and (redetected or not (record_folder / IOManager.LAYOUT_IMAGES_DIR).exists()):
            self._save_layout_images(record, record_folder, layout)

        return layout

    def _save_layout_images(self, record, record_folder: Path, layout: list[list[dict]]) -> None:
        folder = IOManager.save_layout_images(record_folder, self.record_manager.draw_layout(record, layout))
        logger.info(f"Layout images of {record_folder.name}: {len(layout)} page(s) in {folder}")

    def run_tables(self, output_path: Path, on_step: Callable[[str, str], None] | None = None,
                   steps: list[str] | None = None):
        """ Stage 2: the table sub-stages in TableConfig.steps (or STEPS), each over every record written by run_records.

            Args: on_step: Called with (step, "start" | "done") around each sub-stage.
        """

        if self.table_config.skip_tables:
            return

        record_folders = IOManager.find_record_folders(output_path)
        table_pipeline = self.record_manager.table_pipeline

        steps = list(self.table_config.steps if steps is None else steps)
        for step in steps:
            with stage(f"tables.{step}"):
                if step == "structure" and "transcribe" in steps:
                    continue  # ran together with transcribe

                if step == "transcribe" and "structure" in steps:
                    # Transcription (GLM-OCR, local GPU) and structuring (vLLM) at the same time, record by record
                    transcribed, structured, failed = table_pipeline.transcribe_and_structure(record_folders, on_step)
                    GPUController.clear_gpu_memory()
                    logger.info(f"Table structuring finished. (Tables structured: {structured})")
                    if failed:
                        logger.error(f"{failed} table(s) failed structuring, see the FAILED folder of their record.")
                    continue

                if on_step:
                    on_step(step, "start")

                if step == "crop":
                    found = 0
                    for number, record_folder in enumerate(record_folders, start=1):
                        record = IOManager.load_record(record_folder)
                        tables = table_pipeline.crop(record, record_folder, self._layout_for(record, record_folder))
                        logger.info(
                            f"[{number}/{len(record_folders)}] {record_folder.name}: "
                            f"{tables} table(s) on {len(record.images)} page(s)"
                        )
                        found += tables
                    logger.info(f"Table detection finished. (Tables found: {found})")

                elif step == "transcribe":
                    transcribed = table_pipeline.transcribe(record_folders)
                    GPUController.clear_gpu_memory()
                    logger.info(f"Table transcription finished. (Tables transcribed: {transcribed})")

                elif step == "structure":
                    structured, failed = table_pipeline.structure(record_folders)
                    logger.info(f"Table structuring finished. (Tables structured: {structured})")
                    if failed:
                        logger.error(f"{failed} table(s) failed structuring, see the FAILED folder of their record.")

                elif step == "parse":
                    parsed = table_pipeline.parse(record_folders)
                    logger.info(f"Rule parsing finished. (Shareholder registers parsed: {parsed})")

                elif step == "excel":
                    exported = table_pipeline.excel(record_folders)
                    logger.info(f"Excel export finished. (Tables exported: {exported})")

                if on_step:
                    on_step(step, "done")

        GPUController.clear_gpu_memory()
        logger.info(f"Tables stage finished. (Records: {len(record_folders)})")

    def run_ocr(self, output_path: Path):
        """ Stage 3: body OCR, searchable PDF, ocr_data.json and the index CSV row for every record. """

        record_folders = IOManager.find_record_folders(output_path)

        for record_folder in record_folders:
            record = IOManager.load_record(record_folder)
            layout = self._layout_for(record, record_folder)
            ocr_data = self.record_manager.run_ocr(record, layout)
            tables_summary = IOManager.load_tables_index(record_folder)

            IOManager.save_record_to_json(record, record_folder, ocr_data, tables_summary)
            IOManager.generate_pdf_from_record(record_folder, ocr_data)
            IOManager.update_records_csv(record, record_folder, output_path, tables_summary)

        GPUController.clear_gpu_memory()
        logger.info(f"OCR stage finished. (Records: {len(record_folders)})")
