import re
import runpy
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_FOLDER), str(PROJECT_FOLDER / "eval")]

import streamlit as st

from build_sample import build
from core import ai, pdf
from core.models import QuestionDraft, QuizDraft

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@st.cache_resource
def sample_pdf():
    return build()


class FakeUpload:
    file_id = "fake-upload"

    def getvalue(self):
        return sample_pdf()


st.file_uploader = lambda *args, **kwargs: FakeUpload()
calls = st.session_state.setdefault("_calls", [])


def fake_gemini_call(*log_entry):
    if st.session_state.get("_gemini_down"):
        raise ai.AIError("Gemini is down")
    calls.append(log_entry)


def passages(text):
    return re.findall(r"^\[\d+\] (.+)$", text, re.M)


def write_quiz(text, n=10, avoid=()):
    fake_gemini_call("quiz", avoid)
    tag = "Newer" if avoid else "Older"
    return QuizDraft(questions=[
        QuestionDraft(question=f"{tag} question {LETTERS[index]}?", options=["Right", "Wrong", "Other", "Neither"],
                      answer_index=0, answer_statement=f"Right: {passage}", explanation=passage,
                      topic=f"Topic {LETTERS[index]}", sources=[index + 1])
        for index, passage in enumerate(passages(text)[:n])])


ai.write_quiz = write_quiz


def logged(name, function):
    def wrapper(*args):
        st.session_state.setdefault("_calls", []).append((name,))
        return function(*args)
    return wrapper


if not hasattr(pdf.slice_pages, "__wrapped__"):
    for name in ("page_count", "slice_pages"):
        wrapper = logged(name, getattr(pdf, name))
        wrapper.__wrapped__ = getattr(pdf, name)
        setattr(pdf, name, wrapper)

runpy.run_path(str(PROJECT_FOLDER / "app.py"), run_name="__main__")
