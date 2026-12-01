import numpy as np

from ultralytics import YOLO
from PIL import Image

from src.checks.uncovered_ink import Config as InkConfig, describe_fixes, fix_regions
from src.processors.record_processor.pipeline.header_validator import HeaderValidator
from src.processors.record_processor.pipeline.image_processor import ImageProcessor
from src.processors.record_processor.pipeline.result_processor import ResultProcessor

from src.processors.record_processor.data import ConfigParameter, MappedPrediction

from src.processors.record_processor.utils import GPUController

import logging
logger = logging.getLogger(__name__)

class VisionAnalyzer:

    HEADER_OCR_PROMPT = "Transcribe the text in this image exactly as printed, including any numbers and punctuation."

    def __init__(self, config: ConfigParameter, yolo_model_file_path: str, glm_ocr):
        """ Args: glm_ocr (GLMOCREngine): Shared GLM-OCR engine, injected so the model is only loaded once. """

        self.yolo_model = YOLO(yolo_model_file_path)

        # Clear cache after model initialization
        GPUController.clear_gpu_memory()

        self.image_processor = ImageProcessor(config)
        self.config = config
        self.glm_ocr = glm_ocr


    def detect_layout(self, image: Image.Image) -> list[dict]:
        """ All YOLO layout regions on a page, with the layout fixes of config.correct_bbox and config.missing_bbox.

            Returns: A list of dictionaries with 'bbox', 'label' and 'confidence' keys. Boxes extended by the
            correction also have 'corrected': True, Text regions added for missed text 'missed': True (confidence 0).
        """

        regions = []
        for result in self.yolo_model.predict(image, conf=self.config.yolo_confidence, stream=True, verbose=False):
            for mapped_prediction in self.confident_enough(ResultProcessor.process_result(result)):
                regions.append({
                    "bbox": [int(c) for c in mapped_prediction.bbox],
                    "label": mapped_prediction.label,
                    "confidence": float(mapped_prediction.confidence),
                })

        if self.config.correct_bbox or self.config.missing_bbox:
            page = np.array(image.convert("RGB"))[:, :, ::-1]  # BGR, as OpenCV reads it
            regions, _ = fix_regions(page, regions, InkConfig(), self.config.correct_bbox, self.config.missing_bbox)
            corrected = sum(1 for region in regions if region.get("corrected"))
            missed = sum(1 for region in regions if region.get("missed"))
            done = [f"{corrected} box(es) extended" if self.config.correct_bbox else None,
                    f"{missed} Text region(s) added for missed text" if self.config.missing_bbox else None]
            logger.info(f"Layout fixes: {', '.join(part for part in done if part)}")
            for line in describe_fixes(regions):
                logger.info(f"  {line}")
        return regions

    def confident_enough(self, predictions: list[MappedPrediction]) -> list[MappedPrediction]:
        """ PREDICTIONS without those below their label's threshold in yolo_label_confidence. """

        thresholds = self.config.yolo_label_confidence
        return [p for p in predictions if p.confidence >= thresholds.get(p.label, 0.0)]

    def find_header_candidates(self, image: Image.Image, regions: list[dict]) -> list[list[int]]:
        """ Finds the regions that could be a record header among the layout regions of a given image.
            Only uses the layout model, the candidates still have to be read by transcribe_record_headers.

        Args: image (Image.Image): Image to be checked.
        Args: regions (list[dict]): Layout regions of the image, from detect_layout.

        Returns: list with the bounding box of every header candidate.
        """

        if not regions:
            logger.info(f"No layout predictions..")
            return []

        image_width, image_height = image.size
        verified_predictions = []

        for region in regions:
            mapped_prediction = MappedPrediction(region["bbox"], region["confidence"], region["label"])

            if self.is_sus_table(mapped_prediction, image_width, image_height):
                new_predictions = self.redetect_region(image, mapped_prediction.bbox, mapped_prediction)
                verified_predictions.extend(new_predictions)
            else:
                verified_predictions.append(mapped_prediction)

        record_header_predictions = [prediction for prediction in verified_predictions if HeaderValidator.is_record_header_candidate(prediction, self.config.header_candidate_labels)]
        if not record_header_predictions:
            logger.info(f"No record headers found in layout predictions...")

        return [[int(c) for c in prediction.bbox] for prediction in record_header_predictions]

    def transcribe_record_headers(self, image: Image.Image, candidates: list[list[int]]) -> list | None:
        """ Reads the header candidates of a given image and keeps the ones that are a record header.

        Args: image (Image.Image): Image the candidates were found on.
        Args: candidates (list[list[int]]): Bounding boxes of the candidates, from find_header_candidates.

        Returns: list of dictionaries for each header with their bounding box and text.
        """

        if not candidates:
            return None

        headers_on_page = []
        pad = self.config.padding
        crops = [image.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(image.width, bbox[2] + pad),
                             min(image.height, bbox[3] + pad))) for bbox in candidates]
        # All candidates of the page at once (in parallel against the GLM-OCR server)
        for bbox, text in zip(candidates, self.glm_ocr.ocr_many(crops, prompt=self.HEADER_OCR_PROMPT)):

            valid = HeaderValidator.is_valid_section_header(text)

            status = "VALID" if valid else "INVALID"
            logger.info(f'{status} recordheader found at {text[:50]}...' if len(
                text) > 50 else f"{status} recordheader found at {text}")

            if valid:
                headers_on_page.append({
                    "bbox": bbox,
                    "text": text})

        # Clear GPU memory after processing headers
        GPUController.clear_gpu_memory()

        headers_on_page = self.drop_overlapping_headers(headers_on_page)

        return headers_on_page if headers_on_page else None

    @staticmethod
    def drop_overlapping_headers(headers: list[dict]) -> list[dict]:
        """ The layout model sometimes detects the same header twice, which would split off an empty record.
            Of headers that overlap, only the largest one is kept.

        Args: headers (list[dict]): Headers with their bounding box and text.

        Returns: The headers without the ones that overlap a larger header.
        """

        def area(box: list) -> int:
            return (box[2] - box[0]) * (box[3] - box[1])

        kept = []
        for header in sorted(headers, key=lambda header: area(header["bbox"]), reverse=True):
            a = header["bbox"]
            overlaps = False
            for other in kept:
                b = other["bbox"]
                width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                if width > 0 and height > 0 and width * height > 0.5 * area(a):
                    overlaps = True
                    break

            if overlaps:
                logger.info(f"Duplicate recordheader left out at {a}")
            else:
                kept.append(header)

        return kept

    def redetect_region(self, image: Image.Image, bbox: list, original_prediction: MappedPrediction) -> list:
        """ Re-analyzes a region by splitting along the spine if found, running detection on each half.

        Args: config: (ConfigParameter): Configuration object.
        Args: image (Image.Image): Full page image.
        Args: bbox (list): Region to re-analyze [x1, y1, x2, y2].
        Args: original_prediction (MappedPrediction): Prediction for the region.

        Returns: Re-mapped predictions for each half, or original if no spine detected.
        """

        x1, y1, x2, y2 = [int(c) for c in bbox]
        cropped = image.crop((x1, y1, x2, y2))
        cropped_array = np.array(cropped)

        spine_pos = self.image_processor.find_spine_position(cropped_array)

        if spine_pos is None:
            # No spine found - keep original prediction
            logger.warning("No spine detected, keeping original prediction!")
            return [original_prediction]

        # Spine found - split and redetect
        logger.info(f"  Spine detected at x={spine_pos}, splitting region into two halves")
        h, w = cropped_array.shape[:2]
        left_half = cropped.crop((0, 0, spine_pos, h))
        right_half = cropped.crop((spine_pos, 0, w, h))

        images = [left_half, right_half]
        offsets = [0, spine_pos]

        mapped_predictions = []

        for image, region_x_offset in zip(images, offsets):
            results = self.yolo_model.predict(image, conf=self.config.yolo_confidence, stream=True, verbose=False)

            for result in results:
                mapped_prediction = self.confident_enough(ResultProcessor.process_result(result, x1 + region_x_offset, y1))

                mapped_predictions.extend(mapped_prediction)

        return mapped_predictions

    def is_sus_table(self, prediction: MappedPrediction, image_width: int, image_height: int) -> bool:
        """ Detects if a prediction spans more than half a page, this could mean that it overrides headers.

        Args: config: (ConfigParameter): Configuration object.
        Args: prediction: (MappedPrediction): prediction made by computer vision model.
        Args: image_width: (int): width of image
        Args: image_height: (int): height of image

        Returns: Is sus table or not.
        """

        """ TEMPORARY HARDCODE """
        if prediction.label != "Table":
            return False

        if prediction.confidence >= self.config.sus_table_confidence_threshold:
            return False

        bbox = prediction.bbox
        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]
        bbox_area = bbox_width * bbox_height
        image_area = image_width * image_height
        area_fraction = bbox_area / image_area

        if area_fraction <= self.config.sus_table_area_threshold:
            logger.info(f"Table detection check passed!")
            return False
        else:
            logger.info(f"Sus table detected: conf={prediction.confidence:.2f}, area_fraction={area_fraction:.2f}")
            return True