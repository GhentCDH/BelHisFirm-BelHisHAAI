"""Which pipeline stage a log line comes from, now that stages overlap (record splitting, table transcription and
structuring, body OCR run at the same time, the structuring in threads of its own).

Code sets its stage with `with stage("tables.transcribe"):` or `@in_stage("tables.structure")`; StageFilter puts it on
every log record of that thread as `record.stage`, and the pipeline CLI writes it in front of the line
("[tables.structure] Structured ..."), which belhishaai colors per stage (belhisapp.pipeline_runner.stage_color).
"""

import functools
import logging
from contextlib import contextmanager
from contextvars import ContextVar

current_stage: ContextVar[str | None] = ContextVar("pipeline_stage", default=None)


@contextmanager
def stage(name: str):
    token = current_stage.set(name)
    try:
        yield
    finally:
        current_stage.reset(token)


def in_stage(name: str):
    """ Decorator: the function's log lines belong to stage NAME, in whatever thread it runs. """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with stage(name):
                return fn(*args, **kwargs)
        return wrapper
    return decorate


class StageFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.stage = current_stage.get()
        return True
