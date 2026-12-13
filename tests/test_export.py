import io

from pypdf import PdfReader

from core.export import notes_markdown, notes_pdf, safe_filename
from core.models import Check, Line, Notes, Section, Term


def test_safe_filename_drops_characters_windows_rejects():
    assert safe_filename("Unit 2: Cells/Tissues?") == "Unit 2 Cells Tissues"
    assert safe_filename('A "quoted" <title>.') == "A quoted title"
    assert safe_filename("Normal title") == "Normal title"


def test_safe_filename_falls_back_when_nothing_is_left():
    assert safe_filename("  ...  ") == "notes"
    assert safe_filename("") == "notes"


def test_safe_filename_is_capped():
    assert len(safe_filename("x" * 300)) == 80


def test_notes_markdown_has_every_part():
    notes = Notes(title="Cells", summary="About cells.", sections=[Section(heading="Parts", points=[Line(text="Nucleus", pages=[2, 3])])],
                  key_terms=[Term(term="Cell", meaning="Smallest unit of life")], remember=[Line(text="Cells divide")])
    markdown = notes_markdown(notes)
    for line in ["# Cells", "## Parts", "- Nucleus (p. 2, 3)", "- **Cell**: Smallest unit of life", "- Cells divide"]:
        assert line in markdown.splitlines()


def pdf_text(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return reader, "\n".join(page.extract_text() for page in reader.pages)


def test_notes_pdf_has_every_part_and_the_science_symbols():
    notes = Notes(title="Motion & <Forces>", summary="Force changes motion.",
                  sections=[Section(heading="Second law", points=[Line(text="Force → Δv; θ ≥ 30°", pages=[4, 5])])],
                  key_terms=[Term(term="Inertia", meaning="resistance to change (Σ = 0)")],
                  remember=[Line(text="6 CO2 + 6 H2O → glucose", pages=[2])],
                  check=Check(mode="ai", passed=9, replaced=1, passages=12))
    reader, text = pdf_text(notes_pdf(notes))
    assert reader.metadata.title == "Motion & <Forces>"
    for expected in ["Motion & <Forces>", "Must remember", "6 CO2 + 6 H2O → glucose (p. 2)", "Key terms",
                     "Inertia: resistance to change (Σ = 0)", "Second law", "Force → Δv; θ ≥ 30° (p. 4, 5)",
                     "9 of 10 claims passed", "Page 1"]:
        assert expected in text


def test_notes_pdf_works_without_optional_parts():
    notes = Notes(title="Empty", summary="Nothing else.", sections=[], key_terms=[], remember=[],
                  check=Check(mode="offline"))
    reader, text = pdf_text(notes_pdf(notes))
    assert len(reader.pages) == 1 and "without Gemini" in text
    assert "Must remember" not in text and "Key terms" not in text


def test_long_notes_flow_onto_more_pages():
    points = [Line(text=f"Point number {index} about the topic.", pages=[index]) for index in range(1, 120)]
    notes = Notes(title="Long", summary="Many points.", sections=[Section(heading="Topic", points=points)],
                  key_terms=[], remember=[])
    reader, text = pdf_text(notes_pdf(notes))
    assert len(reader.pages) > 1 and "Point number 119 about the topic. (p. 119)" in text
