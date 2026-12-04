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

from .prompt import (CLASSIFY_PROMPT, GENERIC_PROMPT, GRID_PROBLEMS_NOTE, GRID_PROMPT, SHAREHOLDER_PROMPT,
                     USER_PROMPT_CLASSIFY, USER_PROMPT_FROM_CELLS, USER_PROMPT_FROM_TEXT,
                     USER_PROMPT_FROM_TEXT_AND_GRID)
from .schema import GENERIC_TABLE_SCHEMA, SHAREHOLDER_REGISTER_SCHEMA, TABLE_KIND_SCHEMA

# Output tokens for one table. The JSON is asked compactly (one line), still a full-page grid of ~80 rows needs
# ~5,000; 9216 cut such tables off when the JSON was pretty-printed. Capped so prompt + output stay within the
# server's context (max_model_len of the vLLM server, 32,000 for qwen3.6-35b-nvfp4)
logger = getLogger(__name__)

_MAX_TOKENS = 24000
_MAX_CONTEXT = 32000
_CHARS_PER_TOKEN = 3  # rough estimate of the prompt's length in tokens, on the safe side for French text
# Output tokens per character of OCR text: the longest valid answers need ~3.2 (a land register's 1,594 characters
# took 5,099 tokens; on the 1880 run the 95th percentile was 2.4 for registers, 1.8 for other tables, none over the
# limit). The limit is that times 4 plus 2,000, so a model stuck in a loop stops after a few thousand tokens instead of
# minutes later at _MAX_TOKENS
_TOKENS_PER_CHAR = 4
# An invalid answer is asked once more, differently, as the same question at temperature 0 gets the same answer: without
# the grid read when it had one (on the 1880 run a shareholder register only got stuck with the grid in the prompt,
# at any temperature, and went through without it), else at _RETRY_TEMPERATURE
_RETRIES = 1
_RETRY_TEMPERATURE = 0.3
# Whitespace characters in a row after which an answer counts as stuck. A compact answer has none between its tokens,
# a pretty-printed one a few dozen at most per line. The vLLM server can forbid that whitespace altogether, the surer
# fix (vLLM 0.28 takes it only at start-up, not per request): vllm serve ... --structured-outputs-config.disable_any_whitespace true
_WHITESPACE_RUN = 200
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
         max_tokens: int, source_name: str, temperature: float = 0.0) -> tuple[dict[str, Any], str]:
    """ One schema-constrained call: the parsed JSON object and the timing suffix for the log.

        The answer is streamed so a model stuck writing whitespace is stopped at once: the constrained decoding lets
        it put any amount of spaces and newlines between the JSON's tokens, and on the 1880 run it wrote nothing else
        until max_tokens (minutes of server time for a failure). Stopping the stream ends the request on the server.
        vLLM 0.28 only forbids that whitespace server-wide, see _WHITESPACE_RUN. """

    start = time.monotonic()
    stream = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=ResponseFormatJSONSchema(
            type="json_schema",
            json_schema={"name": schema_name, "schema": schema, "strict": True},
        ),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        stream=True,
        stream_options={"include_usage": True},
    )
    parts: list[str] = []
    finish_reason, usage, blank = None, None, 0
    try:
        for chunk in stream:
            usage = chunk.usage or usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            finish_reason = chunk.choices[0].finish_reason or finish_reason
            if not delta:
                continue
            parts.append(delta)
            blank = blank + len(delta) if delta.isspace() else len(delta) - len(delta.rstrip())
            if blank >= _WHITESPACE_RUN:
                raise TranscriptionError(
                    f"The model got stuck writing whitespace for {source_name} ({blank} characters in a row), "
                    f"stopped", raw_content="".join(parts))
    finally:
        stream.close()
    elapsed = time.monotonic() - start

    content = "".join(parts)
    if not content:
        raise TranscriptionError(f"Empty response from model for {source_name}")
    if finish_reason == "length":
        raise TranscriptionError(
            f"The model's answer for {source_name} was cut off at the limit of {max_tokens} tokens: a valid answer "
            f"takes far fewer, so it was most likely repeating itself (see the raw output)", raw_content=content)
    try:
        return json.loads(content), _timing_suffix(elapsed, usage)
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
                            kind: str = "financial_statement", grid_text: str | None = None,
                            cells_text: str | None = None, grid_problems: list[str] | None = None) -> dict[str, Any]:
    """Structure an already-OCR'd table transcription (plain text, from GLMOCREngine) into JSON via schema-
    constrained decoding, with the prompt and schema of its KIND (one of TABLE_KINDS, see routing.py): a shareholder
    register gets SHAREHOLDER_PROMPT and only the register schema, a financial statement GENERIC_PROMPT and any
    other table GRID_PROMPT, both with only the generic table schema. The model never sees the image, only text:
    - CELLS_TEXT (a financial statement whose grid read can lead, see merge.py): that one table only, the grid's
      rows and columns with the plain read's text and rules
    - else GRID_TEXT (the table's grid read as text, one row per line, cells separated by " | ", see grid_read.py)
      next to the plain text, to put every value of the plain text in its row and column; GRID_PROBLEMS (why the
      grid of a financial statement can't lead) are named in the prompt, so the plain text leads
    - else the plain text only

    The answer is wrapped in the stored TABLE_SCHEMA shape ({"is_shareholder_register", "shareholder_register",
    "generic_table"}), so the later sub-stages read it as before. The result carries extra keys: "plain_text" (the
    raw ocr_text passed in), "grid_used" (whether the answer came with the grid read, as cells or next to the
    text: the retry of an invalid answer leaves it out, see _RETRIES) and "input" ("cells", "text_and_grid" or
    "text": what the answer came from).

    source_name is used only for logging/error messages.
    """
    register = kind == "shareholder_register"
    if register:
        system, schema = SHAREHOLDER_PROMPT, SHAREHOLDER_REGISTER_SCHEMA
    else:
        system, schema = (GENERIC_PROMPT if kind == "financial_statement" else GRID_PROMPT), GENERIC_TABLE_SCHEMA
    has_grid = bool(cells_text or grid_text)
    for attempt in range(_RETRIES + 1):
        with_grid = has_grid and not attempt  # the retry leaves the grid read out, see _RETRIES
        temperature = _RETRY_TEMPERATURE if attempt and not has_grid else 0.0
        if with_grid and cells_text:
            user, source = USER_PROMPT_FROM_CELLS.format(cells=cells_text), "cells"
        elif with_grid:
            note = GRID_PROBLEMS_NOTE.format(problems="; ".join(grid_problems)) if grid_problems else ""
            user, source = USER_PROMPT_FROM_TEXT_AND_GRID.format(text=ocr_text, grid=grid_text, problems=note), "text_and_grid"
        else:
            user, source = USER_PROMPT_FROM_TEXT.format(text=ocr_text), "text"
        max_tokens = min(_MAX_TOKENS, _MAX_CONTEXT - (len(system) + len(user)) // _CHARS_PER_TOKEN - 500,
                         _TOKENS_PER_CHAR * len(ocr_text) + 2000)
        try:
            part, timing = _ask(client, model, system, user, schema, "table", max_tokens, source_name, temperature)
            break
        except TranscriptionError as e:
            if attempt == _RETRIES:
                raise
            logger.warning(f"{source_name}: {e} - asking once more"
                           + (", without the grid read" if with_grid else f", at temperature {_RETRY_TEMPERATURE}"))
    logger.info(f"{source_name}: model answered ({kind}, from {source}, {timing}"
                + (", grid read left out" if has_grid and not with_grid else "") + ")")
    return {
        "is_shareholder_register": register,
        "shareholder_register": part if register else None,
        "generic_table": None if register else part,
        "plain_text": ocr_text,
        "grid_used": with_grid,
        "input": source,
    }
