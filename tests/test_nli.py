import pytest

from core import nli
from fake_nli import ENTAILED, NOT_ENTAILED, FakeNLIModel


def test_best_entailment_is_the_highest_over_all_sentences(fake_nli):
    assert nli.best_entailment("Cells divide.", ["Plants grow.", "Cells divide often."]) == ENTAILED
    assert nli.best_entailment("Cells never divide.", ["Plants grow.", "Cells divide often."]) == NOT_ENTAILED


def test_a_claim_spanning_two_sentences_needs_the_pair(fake_nli):
    sentences = ["Cells are small.", "Cells divide."]
    claim = "Cells are small. Cells divide."
    assert nli.premises(sentences) == ["Cells are small.", "Cells divide.", "Cells are small. Cells divide."]
    assert nli.best_entailment(claim, sentences, with_pairs=False) == NOT_ENTAILED
    assert nli.best_entailment(claim, sentences, with_pairs=True) == ENTAILED


def test_meaning_problems_below_the_threshold(fake_nli):
    assert nli.meaning_problems("Cells divide.", ["Cells divide."]) == []
    assert nli.meaning_problems("Cells never divide.", ["Cells divide."]) == [
        "meaning not supported by source (entailment 0.10)"]


def test_the_entailment_column_comes_from_the_model_config(monkeypatch):
    model = FakeNLIModel(label2id={"entailment": 0, "neutral": 1, "contradiction": 2})
    monkeypatch.setitem(nli.loaded, "model", model)
    assert nli.best_entailment("Cells divide.", ["Cells divide."]) == ENTAILED


def test_without_a_model_nothing_is_rejected():
    assert nli.nli_model() is None
    assert nli.best_entailment("Cells never divide.", ["Cells divide."]) is None
    assert nli.meaning_problems("Cells never divide.", ["Cells divide."]) == []


def test_no_sentences_means_no_check(fake_nli):
    assert nli.best_entailment("Cells divide.", []) is None
    assert fake_nli.hypotheses == []


def test_a_model_that_fails_to_load_is_tried_once(monkeypatch):
    attempts = []

    def broken_loader():
        attempts.append(1)
        raise OSError("model files not found")

    monkeypatch.setattr(nli, "load_nli_model", broken_loader)
    monkeypatch.delitem(nli.loaded, "model")
    assert nli.nli_model() is None
    assert nli.nli_model() is None
    assert attempts == [1]


@pytest.mark.parametrize("threshold, rejected", [(0.05, False), (0.5, True), (0.95, True)])
def test_the_threshold_decides(fake_nli, monkeypatch, threshold, rejected):
    monkeypatch.setattr(nli, "MIN_ENTAILMENT", threshold)
    assert bool(nli.meaning_problems("Cells never divide.", ["Cells divide."])) == rejected
