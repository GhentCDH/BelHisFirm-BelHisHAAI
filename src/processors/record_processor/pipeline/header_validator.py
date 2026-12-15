import re

from src.processors.record_processor.data import MappedPrediction

class HeaderValidator:
    @staticmethod
    def is_valid_section_header(text: str) -> bool:
        """
        Checks if text matches a section header pattern: a record number of 1 to 6 digits, optionally followed by
        "bis" (a record added after another with the same number, e.g. "903bis" or "903 bis"), then a dash
        (e.g. "903. - ...", "903bis. — ...").
        Numbers below 100 don't count when a digit follows the dash, that is a date or a range ("31-12-1905", "10 - 15").

        Args: text (str): Input text.

        Returns: True if valid section header, else False.
        """

        cleaned = text.strip().replace("\n", " ")

        section_header_pattern = re.compile(
            r"(?:^|\n)"  # Start of string or a new line
            r"[^\w]*"  # Optional leading noise (dots, commas, symbols)
            r"(?!\d{1,2}[\s\.,]*[—–\-−]\s*\d)"  # Not a date or a range (31-12-1905, 10 - 15)
            r"(\d{1,6}(?:\s?(?i:bis))?)"  # The ID number (1 to 6 digits), optionally with "bis" behind it (903bis)
            r"[\s\.,]*"  # Optional separator after number
            r"[—–\-−]"  # The mandatory dash
            , re.MULTILINE
        )

        return bool(section_header_pattern.match(cleaned))

    @staticmethod
    def is_record_header_candidate(prediction: MappedPrediction, candidate_labels: set[str]) -> bool:
        """ Checks if a prediction can be considered a record header based on its label.

        Args: prediction (MappedPrediction): Model prediction.
        Args: candidate_labels (set[str]): Labels that qualify as header candidates.

        Returns: True if candidate header, else False.
        """

        return prediction.label in candidate_labels