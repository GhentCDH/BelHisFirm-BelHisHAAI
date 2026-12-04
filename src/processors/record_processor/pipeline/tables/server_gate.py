""" Halts the table processing while the vLLM structuring server is down, instead of failing every table sent to it.

On the 1880 run the server's engine crashed once (a GPU kernel fault in vLLM 0.28): the 8 requests in flight failed
with "EngineCore encountered an issue", and the 103 tables sent during the ~4.5 minutes its container took to restart
failed with "Connection error". Now a table whose request fails with a server error (is_server_error) halts the
gate: no structuring request and no new record's transcription starts until the server answers again, checked every
CHECK_INTERVAL seconds, and then the table is structured again.

A server error while the server is up (it answers the first check at once, e.g. one request it ended with "Internal
server error") is retried too, at most MAX_ERRORS_WHILE_UP times per table: a request that keeps failing on a healthy
server would otherwise be retried for ever, so the table then fails as before.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from logging import getLogger
from threading import Event, Lock

import openai

logger = getLogger(__name__)

CHECK_INTERVAL = 30       # seconds between two checks of a server that is down
CHECK_TIMEOUT = 10        # seconds one check may take
MAX_ERRORS_WHILE_UP = 3   # server errors of one table, with the server up each time, before the table fails


def is_server_error(error: BaseException) -> bool:
    """ Whether ERROR (from the OpenAI client) is the server's fault rather than the request's: no connection, a
        timeout, an HTTP 5xx, or an error the server sent while streaming the answer ("EngineCore encountered an
        issue", "Internal server error"). A 4xx (e.g. a prompt too long for the context) is the request's. """

    if isinstance(error, openai.APIStatusError):
        return error.status_code >= 500
    return isinstance(error, openai.APIError)  # connection errors, timeouts, and errors sent mid-stream


class ServerGate:
    """ Open while the server is up. Threads wait() before every request; a thread whose request failed with a
        server error calls halt_until_up(), which closes the gate until the server answers again. """

    def __init__(self, check: Callable[[], None], interval: float = CHECK_INTERVAL):
        """ CHECK raises when the server does not answer (e.g. listing its models). """

        self._check = check
        self._interval = interval
        self._open = Event()
        self._open.set()
        self._lock = Lock()

    def wait(self) -> None:
        """ Returns at once while the server is up, else when it is up again. """

        self._open.wait()

    def halt_until_up(self, name: str, error: BaseException) -> bool:
        """ Called after the request of table NAME failed with server error ERROR: closes the gate, checks the
            server now and then every CHECK_INTERVAL seconds until it answers, and opens the gate again. A thread
            that comes in while another one is already checking just waits for it. Returns whether the server was
            down (did not answer the first check). """

        if not self._lock.acquire(blocking=False):
            self._open.wait()  # another thread is checking the server
            return True
        try:
            self._open.clear()
            if self._answers():
                logger.warning(f"{name}: the structuring server failed this request but is up "
                               f"({type(error).__name__}: {error})")
                return False
            logger.warning(f"Structuring server unreachable ({type(error).__name__}: {error}): table processing "
                           f"halted, checking the server every {self._interval:.0f}s")
            start = time.monotonic()
            while True:
                time.sleep(self._interval)
                if self._answers():
                    break
                logger.warning(f"Structuring server still unreachable after {time.monotonic() - start:.0f}s, "
                               f"checking again in {self._interval:.0f}s")
            logger.warning(f"Structuring server back after {time.monotonic() - start:.0f}s: table processing "
                           f"continues, the tables it failed are structured again")
            return True
        finally:
            self._open.set()
            self._lock.release()

    def _answers(self) -> bool:
        try:
            self._check()
            return True
        except Exception:
            return False
