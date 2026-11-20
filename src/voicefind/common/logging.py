"""Logging setup (M0, ARCHITECTURE.md §13). Default level is INFO; per ARCHITECTURE.md §14,
call sites must not log raw document text, transcripts, or full query content at INFO — only
ids, hashes, scores, and timings. Content-bearing logs are opt-in at DEBUG only. This module
configures the logging level/format; it is each future module's responsibility to honor that
rule when it adds its own log calls."""

from __future__ import annotations

import logging

from voicefind.common.config import LoggingConfig

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(config: LoggingConfig | None = None) -> None:
    level_name = (config or LoggingConfig()).level.upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        raise ValueError(f"Unknown logging level: {level_name!r}")

    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(handler)
