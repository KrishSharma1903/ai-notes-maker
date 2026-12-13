import os
import sys
from pathlib import Path

import pytest
from pypdf import PageObject
from pypdf.errors import LimitReachedError

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_FOLDER), str(PROJECT_FOLDER / "eval")]

from build_sample import build
from core import ai, ingest, nli
from fake_nli import FakeNLIModel


@pytest.fixture(autouse=True, scope="session")
def no_real_gemini():
    original_key = os.environ.get("GEMINI_API_KEY")
    os.environ["GEMINI_API_KEY"] = ""
    ai.get_client.cache_clear()
    yield
    ai.get_client.cache_clear()
    if original_key is None:
        del os.environ["GEMINI_API_KEY"]
    else:
        os.environ["GEMINI_API_KEY"] = original_key


@pytest.fixture(autouse=True)
def no_nli_model(monkeypatch):
    monkeypatch.setitem(nli.loaded, "model", None)


@pytest.fixture
def fake_nli(monkeypatch):
    model = FakeNLIModel()
    monkeypatch.setitem(nli.loaded, "model", model)
    return model


@pytest.fixture(scope="session")
def sample_pdf():
    return build()


@pytest.fixture(scope="session")
def chunks(sample_pdf):
    return ingest.chunk_pages(ingest.read_pages(sample_pdf))


@pytest.fixture
def page_3_breaks(monkeypatch):
    original_extract_text = PageObject.extract_text

    def extract_text(page, *args, **kwargs):
        if page.page_number == 2:
            raise LimitReachedError("Reached maximum number of tokens per stream.")
        return original_extract_text(page, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", extract_text)
