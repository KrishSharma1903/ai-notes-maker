from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

FAKE_APP = str(Path(__file__).with_name("fake_app.py"))


@pytest.fixture
def at():
    st.cache_data.clear()
    app = AppTest.from_file(FAKE_APP, default_timeout=30).run()
    assert not app.exception
    return app


def open_tab(at, name):
    [control for control in at.segmented_control if name in control.options][0].set_value(name).run()
    assert not at.exception


def button(at, label):
    return [found for found in at.button if found.label == label][0]


def test_pdf_is_read_once_not_on_every_click(at):
    open_tab(at, "Quiz")
    button(at, "Make a 10-question quiz").click().run()
    for _ in range(3):
        open_tab(at, "Notes")
        open_tab(at, "Quiz")
    pdf_calls = [call[0] for call in at.session_state["_calls"] if call[0] in ("page_count", "slice_pages")]
    assert pdf_calls == ["page_count", "slice_pages"]


def test_notes_work_without_gemini(at):
    at.session_state["_gemini_down"] = True
    button(at, "Make notes").click().run()
    assert not at.exception
    assert any("without Gemini" in info.value for info in at.info)
    assert any("(p. 3)" in markdown.value for markdown in at.markdown)


def test_quiz_new_questions_clears_old_answers(at):
    open_tab(at, "Quiz")
    button(at, "Make a 10-question quiz").click().run()
    at.radio[0].set_value(at.radio[0].options[0])
    button(at, "Check my answers").click().run()
    assert at.metric[0].value.endswith("/ 10")
    button(at, "New questions").click().run()
    assert not at.exception
    assert at.session_state["_calls"][-1][1][0] == "Older question A?"
    assert at.session_state["quiz_answers"] is None
    assert all(radio.value is None for radio in at.radio)
    assert "**1. Newer question A?**" in [markdown.value for markdown in at.markdown]


def test_results_say_when_the_meaning_check_was_off(at):
    open_tab(at, "Quiz")
    button(at, "Make a 10-question quiz").click().run()
    assert any("meaning check was off" in caption.value for caption in at.caption)


def test_results_say_when_the_meaning_check_ran(fake_nli, at):
    open_tab(at, "Quiz")
    button(at, "Make a 10-question quiz").click().run()
    assert not at.exception
    assert any("meaning was also checked" in caption.value for caption in at.caption)
    assert fake_nli.hypotheses
