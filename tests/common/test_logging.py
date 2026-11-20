import logging

import pytest

from voicefind.common.config import LoggingConfig
from voicefind.common.logging import configure_logging


def test_configure_logging_sets_requested_level():
    configure_logging(LoggingConfig(level="DEBUG"))
    assert logging.getLogger().level == logging.DEBUG

    configure_logging(LoggingConfig(level="WARNING"))
    assert logging.getLogger().level == logging.WARNING


def test_configure_logging_defaults_to_info_with_no_config():
    configure_logging(None)
    assert logging.getLogger().level == logging.INFO


def test_configure_logging_rejects_unknown_level():
    with pytest.raises(ValueError):
        configure_logging(LoggingConfig(level="NOT_A_LEVEL"))
