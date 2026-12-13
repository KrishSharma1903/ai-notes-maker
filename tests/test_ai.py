import types as pytypes

import pytest
from google.genai import types

from core import ai
from core.models import Transcript


@pytest.fixture
def fake_files(monkeypatch):
    state = {"uploads": 0, "gets": 0, "final": "ACTIVE"}

    class Files:
        def upload(self, file, config):
            state["uploads"] += 1
            assert config.mime_type == "application/pdf"
            return types.File(name="files/x", state="PROCESSING")

        def get(self, name):
            state["gets"] += 1
            return types.File(name=name, state=state["final"] if state["gets"] >= 2 else "PROCESSING")

    client = pytypes.SimpleNamespace(files=Files())
    monkeypatch.setattr(ai, "get_client", lambda: client)
    monkeypatch.setattr(ai.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(ai, "uploaded_pdfs", {})
    return state


def big_pdf(fill=b"1"):
    return b"%PDF" + fill * (ai.INLINE_LIMIT + 1)


def test_small_pdf_is_sent_inline(fake_files):
    assert isinstance(ai.pdf_for_gemini(b"%PDF" + b"0" * 1000), types.Part)
    assert fake_files["uploads"] == 0


def test_big_pdf_is_uploaded_once_and_reused(fake_files):
    first = ai.pdf_for_gemini(big_pdf())
    again = ai.pdf_for_gemini(big_pdf())
    assert first is again
    assert first.state == types.FileState.ACTIVE
    assert fake_files["uploads"] == 1


def test_failed_upload_gives_a_readable_error(fake_files):
    fake_files["final"] = "FAILED"
    with pytest.raises(ai.AIError, match="couldn't process"):
        ai.pdf_for_gemini(big_pdf(b"2"))


def test_notes_prompt_holds_the_passages_and_no_pdf(monkeypatch):
    sent = {}

    def fake_ask_gemini(prompt, answer_format, temperature, pdf_bytes=None):
        sent.update(prompt=prompt, pdf=pdf_bytes)

    monkeypatch.setattr(ai, "ask_gemini", fake_ask_gemini)
    ai.write_notes("[1] Cells are small.")
    assert "[1] Cells are small." in sent["prompt"] and sent["pdf"] is None


def test_only_transcribing_sends_the_pdf(monkeypatch):
    sent = {}

    def fake_ask_gemini(prompt, answer_format, temperature, pdf_bytes=None):
        sent["pdf"] = pdf_bytes
        return Transcript(pages=["one", "two"])

    monkeypatch.setattr(ai, "ask_gemini", fake_ask_gemini)
    assert ai.transcribe(b"%PDF", 2) == ["one", "two"]
    assert sent["pdf"] == b"%PDF"


def test_new_set_prompt_lists_the_old_questions(monkeypatch):
    sent = []
    monkeypatch.setattr(ai, "ask_gemini", lambda prompt, *args, **kwargs: sent.append(prompt))
    ai.write_quiz("[1] x")
    ai.write_quiz("[1] x", avoid=("Old question one?", "Old question two?"))
    first, new_quiz = sent
    assert "Don't repeat" not in first
    assert "  - Old question one?" in new_quiz and "  - Old question two?" in new_quiz
