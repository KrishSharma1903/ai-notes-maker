from pathlib import Path

import pytest

from core import ai, ingest, pipeline
from core.models import NotesDraft, PointDraft, QuestionDraft, QuizDraft, SectionDraft, TermDraft


@pytest.fixture(scope="module")
def document(sample_pdf):
    return pipeline.load(sample_pdf)


def down(*args, **kwargs):
    raise ai.AIError("Gemini is down")


def page_of(document, page):
    return [chunk for chunk in document.chunks if chunk["page"] == page]


def source_for(passages: str, phrase: str) -> int:
    for block in passages.split("\n\n"):
        if phrase in block:
            return int(block[1:block.index("]")])
    raise AssertionError(f"{phrase!r} wasn't in the evidence")


def test_every_passage_has_a_real_page(document):
    assert {c["page"] for c in document.chunks} == set(range(1, 13))
    assert not document.unread


def test_page_numbers_start_at_the_chosen_page(sample_pdf):
    assert pipeline.load(sample_pdf, first_page=40).chunks[0]["page"] == 40


def test_notes_keep_good_claims_and_replace_made_up_ones(document, monkeypatch):
    seen = {}

    def write(passages, detail):
        seen["passages"] = passages
        source = source_for(passages, "smallest unit of life")
        return NotesDraft(title="T", summary="About cells.", key_terms=[
            TermDraft(term="Cell", meaning="the smallest unit of life", sources=[source]),
            TermDraft(term="Quark", meaning="a particle inside protons", sources=[source]),
        ], remember=[PointDraft(text="The cell is the smallest unit of life.", sources=[source])], sections=[SectionDraft(
            heading="Cells", points=[
                PointDraft(text="The cell is the smallest unit of life.", sources=[source]),
                PointDraft(text="A typical human cell is about 900 micrometres wide.", sources=[source]),
                PointDraft(text="The cell is the smallest unit of life.", sources=[999]),
            ])])

    monkeypatch.setattr(ai, "write_notes", write)
    notes = pipeline.make_notes(document)
    good, bad, fake_citation = notes.sections[0].points
    assert good.pages == [1]
    assert "900" not in bad.text and bad.pages == [1]
    assert fake_citation.text != "The cell is the smallest unit of life." or fake_citation.pages
    assert [term.term for term in notes.key_terms] == ["Cell"]
    assert notes.check.mode == "ai" and notes.check.passed == 3 and notes.check.replaced == 3
    assert notes.check.passages == seen["passages"].count("\n\n") + 1


def test_gemini_gets_a_selection_not_the_whole_pdf(document, monkeypatch):
    seen = {}

    def write(passages, detail):
        seen["passages"] = passages
        return NotesDraft(title="T", summary="S", sections=[], key_terms=[], remember=[])

    monkeypatch.setattr(ai, "write_notes", write)
    pipeline.make_notes(document, "Short")
    assert seen["passages"].count("\n\n") + 1 <= pipeline.NOTES_SIZE["Short"][1]
    assert "stormed the Bastille" in seen["passages"] or len(document.chunks) > 12


def test_a_summary_with_a_wrong_number_is_replaced(document, monkeypatch):
    monkeypatch.setattr(ai, "write_notes", lambda *args: NotesDraft(
        title="T", summary="This booklet has 4000 facts.", sections=[], key_terms=[], remember=[]))
    notes = pipeline.make_notes(document)
    assert "4000" not in notes.summary and notes.summary and notes.check.replaced == 1


def test_notes_are_made_locally_when_gemini_is_down(document, monkeypatch):
    monkeypatch.setattr(ai, "write_notes", down)
    notes = pipeline.make_notes(document)
    pdf_text = " ".join(chunk["text"] for chunk in document.chunks)
    assert notes.check.mode == "offline" and "down" in notes.check.reason
    assert notes.sections and all(point.text in pdf_text and point.pages for section in notes.sections for point in section.points)
    assert {term.term for term in notes.key_terms} >= {"Mitochondria", "Allele"}


def test_quiz_rejects_bad_questions_and_shuffle_keeps_the_answer(document, monkeypatch):
    fact = "The pH scale runs from 0 to 14."

    def question(options, answer_index, explanation, sources):
        return QuestionDraft(question=f"Q{explanation[:9]}{len(options)}?", options=options, answer_index=answer_index,
                             answer_statement=fact, explanation=explanation, topic="T", sources=sources)

    def write(passages, n, avoid):
        source = source_for(passages, "pH scale")
        return QuizDraft(questions=[
            question(["14", "7", "9", "20"], 0, fact, [source]),
            question(["14", "7", "9", "20"], 0, "The pH scale runs from 0 to 99.", [source]),
            question(["14", "14", "9", "20"], 0, fact, [source]),
            question(["14", "7", "9"], 0, fact, [source]),
            question(["14", "7", "9", "20"], 7, fact, [source]),
        ])

    monkeypatch.setattr(ai, "write_quiz", write)
    quiz = pipeline.make_quiz(document, 1)
    assert quiz.check.passed == 1 and quiz.check.replaced == 4
    kept_question = quiz.questions[0]
    assert kept_question.options[kept_question.answer_index] == "14" and kept_question.pages == [8]


def test_scanned_pages_are_transcribed_and_only_they_go_to_gemini(sample_pdf, monkeypatch):
    sent = []

    def transcribe(pdf_bytes, page_count):
        sent.append(page_count)
        return ["Tardigrades survive being frozen in deep space and it is a remarkable fact about them."] * page_count

    monkeypatch.setattr(ingest, "pages_to_transcribe", lambda pdf_bytes, pages: [0, 2])
    monkeypatch.setattr(ai, "transcribe", transcribe)
    document = pipeline.load(sample_pdf)
    assert sent == [2] and "Tardigrades" in page_of(document, 3)[0]["text"]
    assert "Mitochondria" not in " ".join(chunk["text"] for chunk in page_of(document, 1))


def test_unreadable_scans_are_reported_when_gemini_is_down(sample_pdf, monkeypatch):
    monkeypatch.setattr(ingest, "pages_to_transcribe", lambda pdf_bytes, pages: [1])
    monkeypatch.setattr(ai, "transcribe", down)
    assert pipeline.load(sample_pdf, first_page=5).unread == [6]


def entropy_notes(passages, detail):
    source = source_for(passages, "entropy")
    return NotesDraft(title="T", summary="S", key_terms=[], remember=[], sections=[SectionDraft(heading="Heat", points=[
        PointDraft(text="Entropy, a measure of disorder, tends to increase.", sources=[source]),
        PointDraft(text="Entropy, a measure of disorder, tends to decrease.", sources=[source]),
    ])])


def test_the_meaning_check_replaces_a_flipped_claim(document, monkeypatch, fake_nli):
    monkeypatch.setattr(ai, "write_notes", entropy_notes)
    notes = pipeline.make_notes(document, "Detailed")
    kept, flipped = notes.sections[0].points
    assert kept.text == "Entropy, a measure of disorder, tends to increase." and kept.pages == [6]
    assert "decrease" not in flipped.text and flipped.pages == [6]
    assert notes.check.meaning_check == "on" and notes.check.passed == 1 and notes.check.replaced == 1


def test_without_the_nli_model_the_flipped_claim_gets_through(document, monkeypatch):
    monkeypatch.setattr(ai, "write_notes", entropy_notes)
    notes = pipeline.make_notes(document, "Detailed")
    assert notes.sections[0].points[1].text == "Entropy, a measure of disorder, tends to decrease."
    assert notes.check.meaning_check == "unavailable" and notes.check.passed == 2


def ph_quiz(answer_index, answer_statement, explanation="Passage [1] says pure water is neutral."):
    def write(passages, how_many, avoid):
        return QuizDraft(questions=[QuestionDraft(question="What is the pH of pure water?",
                                                  options=["7", "13", "2", "14"], answer_index=answer_index,
                                                  answer_statement=answer_statement,
                                                  explanation=explanation, topic="Acids",
                                                  sources=[source_for(passages, "pH scale")])])
    return write


def test_quiz_questions_are_meaning_checked_on_the_answer_statement(document, monkeypatch, fake_nli):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(0, "Pure water has a pH of 7."))
    quiz = pipeline.make_quiz(document, 1)
    assert quiz.check.passed == 1 and quiz.check.meaning_check == "on"
    assert set(fake_nli.hypotheses) == {"Pure water has a pH of 7."}


def test_a_made_up_number_in_the_explanation_is_still_caught(document, monkeypatch, fake_nli):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(0, "Pure water has a pH of 7.",
                                                  explanation="Pure water is neutral, at a pH of 7.5."))
    quiz = pipeline.make_quiz(document, 1)
    assert quiz.check.passed == 0 and quiz.check.replaced == 1


@pytest.mark.parametrize("explanation", ["Passage 16 says pure water is neutral.",
                                         "Passages 3 and 17 explain that pure water is neutral."])
def test_passage_numbers_in_the_explanation_are_not_facts(document, monkeypatch, explanation):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(0, "Pure water has a pH of 7.", explanation=explanation))
    assert pipeline.make_quiz(document, 1).check.passed == 1


@pytest.mark.parametrize("explanation, shown", [
    ("Passage 16 says pure water is neutral.", "The text says pure water is neutral."),
    ("Passages 3 and 17 explain that pure water is neutral.", "The pages explain that pure water is neutral."),
    ("Pure water is neutral, as passage [1] says.", "Pure water is neutral, as the text says."),
])
def test_the_student_never_sees_passage_numbers(document, monkeypatch, explanation, shown):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(0, "Pure water has a pH of 7.", explanation=explanation))
    assert pipeline.make_quiz(document, 1).questions[0].explanation == shown


def test_a_made_up_number_next_to_a_passage_reference_is_still_caught(document, monkeypatch):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(0, "Pure water has a pH of 7.",
                                                  explanation="Passage 16 says pure water has a pH of 7.5."))
    assert pipeline.make_quiz(document, 1).check.replaced == 1


def test_a_wrong_option_marked_with_a_true_statement_is_rejected(document, monkeypatch, fake_nli):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(1, "Pure water has a pH of 7."))
    quiz = pipeline.make_quiz(document, 1)
    assert quiz.check.passed == 0 and quiz.check.replaced == 1
    assert fake_nli.hypotheses == []


def test_a_statement_naming_the_wrong_option_fails_the_meaning_check(document, monkeypatch, fake_nli):
    monkeypatch.setattr(ai, "write_quiz", ph_quiz(1, "Pure water has a pH of 13."))
    quiz = pipeline.make_quiz(document, 1)
    assert quiz.check.passed == 0 and quiz.check.replaced == 1
    assert "Pure water has a pH of 13." in fake_nli.hypotheses


@pytest.mark.parametrize("statement, option, named", [
    ("Pure water has a pH of 7.", "7", True),
    ("The pH scale runs from 0 to 14.", "1", False),
    ("Mitochondria release energy from food.", "mitochondria.", True),
    ("Ribosomes build proteins.", "Mitochondria", False),
    ("Anything at all.", " ", False),
    ("Eukaryotic cells keep their DNA inside a nucleus.", "Eukaryotic cell", True),
    ("If one bulb breaks the others stay lit.", "Because if one bulb breaks the others stay lit", True),
    ("In the stomach the enzyme pepsin breaks down protein.", "In the stomach by pepsin", True),
    ("Litmus turns red in acid.", "Red", True),
    ("Litmus turns blue in a base.", "Red", False),
    ("Only about 10 percent of energy passes on.", "About 20 percent of energy passes on", False),
    ("A contract having terms which cause significant change in the rights of the consumer.",
     "Terms causing significant change in the consumer's rights", True),
    ("The burden of proof shall lie on the person raising such defence.",
     "The burden of proof lies on the person raising such defence", True),
    ("Heat moves through solids by conduction.", "Convection", False),
    ("The burden of proof shall lie on the consumer.", "The burden of proof lies on the trader", False),
    ("The expression does not include goods bought for self-employment.", "It does not include goods", True),
    ("Unless the seller builds homes or flats.", "A seller of homes", True),
    ("Refund the money within thirty days.", "Within thirty days", True),
])
def test_the_statement_must_name_the_marked_option(statement, option, named):
    assert pipeline.names_the_answer(statement, option) == named


def test_the_meaning_check_is_skipped_for_a_pdf_not_in_english(document, monkeypatch, fake_nli):
    monkeypatch.setattr(ai, "write_notes", entropy_notes)
    hindi_pdf = pipeline.Document(chunks=document.chunks, unread=[], english=False)
    notes = pipeline.make_notes(hindi_pdf, "Detailed")
    assert notes.check.meaning_check == "not English" and fake_nli.hypotheses == []


def test_real_gemini_quiz_questions_pass_the_checks(document, monkeypatch):
    draft = QuizDraft.model_validate_json((Path(__file__).parent / "data" / "gemini_quiz.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ai, "write_quiz", lambda *args: draft)
    quiz = pipeline.make_quiz(document, 10)
    assert quiz.check.passed == 10 and quiz.check.replaced == 0


def test_an_unreadable_page_is_sent_to_gemini_to_read(sample_pdf, monkeypatch, page_3_breaks):
    sent = []

    def transcribe(pdf_bytes, page_count):
        sent.append(page_count)
        return ["Gregor Mendel studied pea plants and worked out how traits are passed on to offspring."] * page_count

    monkeypatch.setattr(ai, "transcribe", transcribe)
    document = pipeline.load(sample_pdf)
    assert sent == [1] and "pea plants" in page_of(document, 3)[0]["text"] and not document.unread


def test_an_unreadable_page_is_reported_when_gemini_is_down(sample_pdf, monkeypatch, page_3_breaks):
    monkeypatch.setattr(ai, "transcribe", down)
    document = pipeline.load(sample_pdf, first_page=5)
    assert document.unread == [7] and not page_of(document, 7)
