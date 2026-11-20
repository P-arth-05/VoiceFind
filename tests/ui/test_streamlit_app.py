"""Headless execution of the Streamlit script via Streamlit's own AppTest harness.

This runs the real app body (widgets, branching, API calls) against a live API — stronger
evidence than an HTTP 200 on the shell page, which Streamlit serves before the script runs.
It still does not verify visual layout or browser interaction.
"""

from pathlib import Path

import pytest

from voicefind.ui import streamlit_app

APP_PATH = str(Path(streamlit_app.__file__))


def app_test(base_url: str):
    """Preset the API URL through session_state: AppTest widgets don't exist until after the
    first run, so they cannot be set beforehand."""
    from streamlit.testing.v1 import AppTest

    harness = AppTest.from_file(APP_PATH, default_timeout=60)
    harness.session_state["api_url"] = base_url
    return harness


def test_app_runs_against_a_live_api(api):
    harness = app_test(api.base_url).run()

    assert not harness.exception
    assert "VoiceFind" in harness.title[0].value


def test_app_shows_document_counts(api):
    harness = app_test(api.base_url).run()

    metric_values = [metric.value for metric in harness.sidebar.metric]
    assert "2" in metric_values


def test_app_offers_only_available_conditions(api):
    """Capability-driven: a BM25-only server must not offer hybrid conditions (§1).

    AppTest reports options already passed through `format_func`, hence the label.
    """
    harness = app_test(api.base_url).run()

    assert harness.selectbox[0].options == ["BM25 only (keyword)"]


def test_app_hides_answer_toggle_without_a_rag_backend(api):
    harness = app_test(api.base_url).run()

    labels = [checkbox.label for checkbox in harness.checkbox]
    assert not any("answer" in label.lower() for label in labels)


def test_app_searches_and_renders_hits(api):
    harness = app_test(api.base_url).run()

    harness.text_input(key="query").set_value("deadlock circular wait").run()
    search = next(button for button in harness.button if button.label == "Search")
    search.click().run()

    assert not harness.exception
    rendered = " ".join(block.value for block in harness.markdown)
    assert "deadlock.txt" in rendered
    assert "file(s)" in " ".join(header.value for header in harness.subheader)


def test_app_reports_an_unreachable_api_instead_of_crashing():
    harness = app_test("http://127.0.0.1:1").run()

    assert not harness.exception
    assert any("Could not reach" in error.value for error in harness.error)


def test_app_reindex_button_reports_a_summary(api):
    harness = app_test(api.base_url).run()

    reindex = next(
        button for button in harness.sidebar.button if button.label == "Re-index"
    )
    reindex.click().run()

    assert not harness.exception
    assert any("unchanged" in success.value for success in harness.sidebar.success)
