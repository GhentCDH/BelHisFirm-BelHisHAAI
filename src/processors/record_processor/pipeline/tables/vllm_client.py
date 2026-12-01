"""Thin OpenAI-compatible client for a vLLM server hosting a vision-language model.

Adapted from BelHisFirm---HisTableFinder's transcribe_tables/vllm_client.py.
Only the text-only structuring path is ported (structure_transcription) -
GLM-OCR already did the image reading (see GLMOCREngine), so this client
never sends the model an image itself.
"""

from __future__ import annotations

import json
import time
from typing import Any

from logging import getLogger

from openai import OpenAI
from openai.types.shared_params import ResponseFormatJSONSchema

from .prompt import CLASSIFY_PROMPT, GENERIC_PROMPT, GRID_PROMPT, SHAREHOLDER_PROMPT, USER_PROMPT_CLASSIFY, USER_PROMPT_FROM_TEXT
from .schema import GENERIC_TABLE_SCHEMA, SHAREHOLDER_REGISTER_SCHEMA, TABLE_KIND_SCHEMA

# Output tokens for one table. The JSON is asked compactly (one line), still a full-page grid of ~80 rows needs
# ~5,000; 9216 cut such tables off when the JSON was pretty-printed. Capped so prompt + output stay within the
# server's context (max_model_len of the vLLM server, 32,000 for qwen3.6-35b-nvfp4)
logger = getLogger(__name__)

_MAX_TOKENS = 24000
_MAX_CONTEXT = 32000
_CHARS_PER_TOKEN = 3  # rough estimate of the prompt's length in tokens, on the safe side for French text
# Output tokens per character of OCR text: the longest valid answers need ~3.2 (a land register's 1,594 characters
# took 5,099 tokens). The limit is that times 4 plus 2,000, so a model stuck writing whitespace (the constrained
# decoding allows it) stops after a few thousand tokens instead of minutes later at _MAX_TOKENS
_TOKENS_PER_CHAR = 4
_RETRIES = 1  # an invalid answer is asked once more: the same table usually goes through the second time
_CLASSIFY_CHARS = 3000  # the start of a table the classification call sees


def _timing_suffix(elapsed: float, usage: Any) -> str:
    tokens = getattr(usage, "completion_tokens", None)
    if not tokens:
        return f"{elapsed:.1f}s"
    return f"{elapsed:.1f}s, {tokens} tok, {tokens / elapsed:.1f} tok/s"


class TranscriptionError(Exception):
    """Raised when a model response can't be turned into a table transcription.

    Carries the raw (unparsed) model output, if any was received, so callers can
    save it for inspection even though it didn't parse as valid JSON.
    """

    def __init__(self, message: str, raw_content: str | None = None) -> None:
        super().__init__(message)
        self.raw_content = raw_content


def make_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key="EMPTY")


def _ask(client: OpenAI, model: str, system: str, user: str, schema: dict[str, Any], schema_name: str,
         max_tokens: int, source_name: str) -> tuple[dict[str, Any], str]:
    """ One schema-constrained call: the parsed JSON object and the timing suffix for the log. """

    start = time.monotonic()
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        response_format=ResponseFormatJSONSchema(
            type="json_schema",
            json_schema={"name": schema_name, "schema": schema, "strict": True},
        ),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    elapsed = time.monotonic() - start

    content = response.choices[0].message.content
    if not content:
        raise TranscriptionError(f"Empty response from model for {source_name}")
    try:
        return json.loads(content), _timing_suffix(elapsed, response.usage)
    except json.JSONDecodeError as e:
        raise TranscriptionError(f"Invalid JSON from model for {source_name}: {e}", raw_content=content) from e


def classify_transcription(client: OpenAI, model: str, ocr_text: str, title: str | None, source_name: str) -> str:
    """ The kind of an already-OCR'd table (one of TABLE_KINDS), for when routing.classify_by_rules can't tell. Only
        the start of a long table is sent, its kind shows in its first rows. """

    user = USER_PROMPT_CLASSIFY.format(title=title or "(none)", text=ocr_text[:_CLASSIFY_CHARS])
    result, timing = _ask(client, model, CLASSIFY_PROMPT, user, TABLE_KIND_SCHEMA, "table_kind", 64, source_name)
    logger.info(f"{source_name}: classified as {result['table_kind']} ({timing})")
    return result["table_kind"]


def structure_transcription(client: OpenAI, model: str, ocr_text: str, source_name: str,
                            kind: str = "financial_statement") -> dict[str, Any]:
    """Structure an already-OCR'd table transcription (plain text, from GLMOCREngine) into JSON via schema-
    constrained decoding, with the prompt and schema of its KIND (one of TABLE_KINDS, see routing.py): a shareholder
    register gets SHAREHOLDER_PROMPT and only the register schema, a financial statement GENERIC_PROMPT and any
    other table GRID_PROMPT, both with only the generic table schema. The model never sees the image, only the already-OCR'd text.

    The answer is wrapped in the stored TABLE_SCHEMA shape ({"is_shareholder_register", "shareholder_register",
    "generic_table"}), so the later sub-stages read it as before. The result carries an extra "plain_text" key (the
    raw ocr_text passed in) so the original OCR transcription is kept alongside the structured JSON.

    source_name is used only for logging/error messages.
    """
    register = kind == "shareholder_register"
    if register:
        system, schema = SHAREHOLDER_PROMPT, SHAREHOLDER_REGISTER_SCHEMA
    else:
        system, schema = (GENERIC_PROMPT if kind == "financial_statement" else GRID_PROMPT), GENERIC_TABLE_SCHEMA
    user = USER_PROMPT_FROM_TEXT.format(text=ocr_text)
    max_tokens = min(_MAX_TOKENS, _MAX_CONTEXT - (len(system) + len(user)) // _CHARS_PER_TOKEN - 500,
                     _TOKENS_PER_CHAR * len(ocr_text) + 2000)
    for attempt in range(_RETRIES + 1):
        try:
            part, timing = _ask(client, model, system, user, schema, "table", max_tokens, source_name)
            break
        except TranscriptionError as e:
            if attempt == _RETRIES:
                raise
            logger.warning(f"{source_name}: {e} - asking once more")
    logger.info(f"{source_name}: model answered ({kind}, {timing})")
    return {
        "is_shareholder_register": register,
        "shareholder_register": part if register else None,
        "generic_table": None if register else part,
        "plain_text": ocr_text,
    }
