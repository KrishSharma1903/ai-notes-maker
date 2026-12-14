import hashlib
from functools import partial

import streamlit as st

from core import pdf, pipeline
from core.export import notes_markdown, notes_pdf, safe_filename
from core.models import Notes, Quiz

st.set_page_config(page_title="AI Notes Maker", page_icon=":material/menu_book:", layout="centered")

MAX_PAGES = 100
QUESTION_COUNTS = [5, 10, 15, 20, 25]


@st.cache_data(max_entries=10, show_spinner=False)
def count_pages(file_id, _pdf_bytes: bytes):
    return pdf.page_count(_pdf_bytes)


@st.cache_data(max_entries=20, show_spinner=False)
def pages_of(file_id, _pdf_bytes: bytes, first, last):
    chosen_pdf = pdf.slice_pages(_pdf_bytes, first, last)
    return chosen_pdf, hashlib.sha1(chosen_pdf).hexdigest()


@st.cache_resource(max_entries=5, show_spinner=False)
def load_document(pages_id, _chosen_pdf: bytes, first):
    return pipeline.load(_chosen_pdf, first)


@st.cache_data(ttl="2h", max_entries=30, show_spinner=False)
def notes_for(pages_id, _document, detail):
    return pipeline.make_notes(_document, detail).model_dump()


@st.cache_data(ttl="2h", max_entries=30, show_spinner=False)
def quiz_for(pages_id, _document, how_many, avoid=()):
    return pipeline.make_quiz(_document, how_many, avoid).model_dump()


def fresh(task, *args):
    result = task(*args)
    if result["check"]["mode"] == "offline":
        task.clear()
    return result


def page_ref(pages):
    return f"p. {', '.join(map(str, pages))}" if pages else ""


def with_pages(line):
    return f"{line.text} *({page_ref(line.pages)})*" if line.pages else line.text


MEANING_CHECK_NOTES = {
    "on": "Each claim's meaning was also checked against the PDF's sentences.",
    "unavailable": "The meaning check was off (its model couldn't load), so only numbers and words were checked.",
    "not English": "This PDF isn't in English, so only numbers were checked.",
}


def show_check(check):
    if check.mode == "offline":
        st.info("Made on this computer from your PDF, without Gemini. The sentences are the PDF's own.",
                icon=":material/offline_bolt:")
        return
    total_claims = check.passed + check.replaced
    text = f":material/verified: Gemini wrote this from {check.passages} passages chosen by the app. "
    text += f"{check.passed} of {total_claims} claims passed the fact check"
    text += f"; {check.replaced} didn't, so they were replaced or removed." if check.replaced else "."
    st.caption(f"{text} {MEANING_CHECK_NOTES.get(check.meaning_check, '')}".strip())


st.session_state.setdefault("pages_id", None)
st.session_state.setdefault("notes", None)
st.session_state.setdefault("quiz", None)
st.session_state.setdefault("quiz_answers", None)


def reset_outputs():
    st.session_state.notes = None
    st.session_state.quiz = None
    st.session_state.quiz_answers = None


st.title("AI Notes Maker", icon=":material/menu_book:")
st.caption("Drop in your PDF. Get short notes and a quiz, each checked against your pages.")

with st.sidebar:
    st.subheader("Your PDF", icon=":material/description:")
    uploaded_file = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed",
                                     help="Lecture slides, a textbook chapter or class notes. Scans work too.")
if uploaded_file is None:
    st.info("Upload a PDF in the side panel to get started.", icon=":material/arrow_back:")
    st.stop()

pdf_bytes = uploaded_file.getvalue()
try:
    total_pages = count_pages(uploaded_file.file_id, pdf_bytes)
except Exception:
    st.error("That file couldn't be read as a PDF. Is it password-protected?", icon=":material/error:")
    st.stop()

with st.sidebar:
    with st.container(horizontal=True):
        first = st.number_input("From page", 1, total_pages, 1)
        last = st.number_input("To page", first, total_pages, min(total_pages, MAX_PAGES))
    st.caption(f"{total_pages} page{'' if total_pages == 1 else 's'} in this PDF")

if last - first + 1 > MAX_PAGES:
    st.warning(f"Pick up to {MAX_PAGES} pages at a time, one chapter or unit works best.",
               icon=":material/warning:")
    st.stop()

chosen_pdf, pages_id = pages_of(uploaded_file.file_id, pdf_bytes, first, last)
with st.spinner("Reading your PDF..."):
    document = load_document(pages_id, chosen_pdf, first)
if not document.chunks:
    st.error("No text could be read from these pages. If it's a scan, Gemini is needed to read it: check your "
             "API key in .env.", icon=":material/error:")
    st.stop()
if document.unread:
    st.warning(f"Couldn't read pages {', '.join(map(str, document.unread))}: they're scans or pictures, or "
               "their text can't be extracted, and Gemini wasn't available to read them. "
               "They're left out of everything below.", icon=":material/warning:")
if pages_id != st.session_state.pages_id:
    st.session_state.pages_id = pages_id
    reset_outputs()

toolbar = st.container(horizontal=True, vertical_alignment="center")
view = toolbar.segmented_control("Make", ["Notes", "Quiz"], default="Notes", required=True,
                                 label_visibility="collapsed")


if view == "Notes":
    with toolbar:
        detail = st.segmented_control("Notes length", list(pipeline.NOTES_SIZE), default="Balanced", required=True,
                                      key="notes_length", persist_state="page", label_visibility="collapsed",
                                      help="How long the notes should be")
        notes_ready = st.session_state.notes is not None and st.session_state.notes[0] == detail
        make_clicked = not notes_ready and st.button("Make notes", type="primary", icon=":material/edit_note:")
    if not notes_ready:
        if not make_clicked:
            st.stop()
        with st.spinner("Reading your PDF and writing notes... (about 20-60 seconds)"):
            st.session_state.notes = (detail, fresh(notes_for, pages_id, document, detail))
        st.rerun()

    notes = Notes(**st.session_state.notes[1])
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header(notes.title)
        st.download_button("PDF", partial(notes_pdf, notes), file_name=f"{safe_filename(notes.title)}.pdf",
                           mime="application/pdf", icon=":material/download:", on_click="ignore",
                           help="Download the notes as a PDF")
        st.download_button("Markdown", notes_markdown(notes), file_name=f"{safe_filename(notes.title)}.md",
                           mime="text/markdown", on_click="ignore", help="Download the notes as Markdown text")
    st.markdown(notes.summary)
    show_check(notes.check)

    if notes.remember:
        st.warning("\n".join(f"- {with_pages(fact)}" for fact in notes.remember), title="Must remember",
                   icon=":material/star:")
    if notes.key_terms:
        with st.container(border=True):
            st.subheader("Key terms", icon=":material/key:")
            term_columns = st.columns(2, gap="medium")
            for index, term in enumerate(notes.key_terms):
                term_columns[index % 2].markdown(f"**{term.term}**: {term.meaning}")
    for section in notes.sections:
        with st.container(border=True):
            st.subheader(section.heading)
            st.markdown("\n".join(f"- {with_pages(point)}" for point in section.points))


else:
    with toolbar:
        question_count = st.segmented_control("Questions", QUESTION_COUNTS, default=10, required=True,
                                              key="question_count", persist_state="page",
                                              label_visibility="collapsed", help="Number of questions")
        settings = (question_count,)
        quiz_ready = st.session_state.quiz is not None and st.session_state.quiz[0] == settings
        make_clicked = not quiz_ready and st.button(f"Make a {question_count}-question quiz", type="primary",
                                                    icon=":material/quiz:")

    def make_quiz(avoid=()):
        with st.spinner("Writing your quiz..."):
            st.session_state.quiz = (settings, fresh(quiz_for, pages_id, document, *settings, avoid))
            st.session_state.quiz_answers = None
        st.rerun()

    if not quiz_ready:
        if not make_clicked:
            st.stop()
        make_quiz()

    quiz = Quiz(**st.session_state.quiz[1])
    if not quiz.questions:
        st.warning("No questions could be made. Gemini is needed for this PDF, or try different pages.",
                   icon=":material/warning:")
        st.stop()
    show_check(quiz.check)
    saved_answers = st.session_state.quiz_answers
    submitted_before = saved_answers is not None

    with st.form("quiz_form"):
        answers = []
        for number, question in enumerate(quiz.questions, 1):
            st.markdown(f"**{number}. {question.question}**")
            if not submitted_before:
                answers.append(st.radio(f"Question {number}", question.options, index=None,
                                        key=f"q{number}_{pages_id}", label_visibility="collapsed"))
                continue
            picked = saved_answers[number - 1]
            correct = question.options[question.answer_index]
            st.radio(f"Question {number}", question.options,
                     index=None if picked is None else question.options.index(picked),
                     key=f"done_q{number}_{pages_id}", label_visibility="collapsed", disabled=True)
            if picked == correct:
                st.success(f"{question.explanation} ({page_ref(question.pages)})", title="Correct",
                           icon=":material/check_circle:")
            else:
                st.error(f"Answer: **{correct.rstrip('.')}**. {question.explanation} ({page_ref(question.pages)})",
                         title="Skipped" if picked is None else "Not quite", icon=":material/cancel:")
        submitted = st.form_submit_button("Check my answers", type="primary", disabled=submitted_before)

    if submitted:
        st.session_state.quiz_answers = answers
        st.rerun()

    if submitted_before:
        is_right = [answer == question.options[question.answer_index]
                    for answer, question in zip(saved_answers, quiz.questions)]
        st.metric("Your score", f"{sum(is_right)} / {len(quiz.questions)}")
        weak_topics = sorted({question.topic for right_answer, question in zip(is_right, quiz.questions)
                              if not right_answer})
        if weak_topics:
            st.info(", ".join(weak_topics), title="Revise these topics", icon=":material/school:")
        else:
            st.balloons()

        def retry():
            st.session_state.quiz_answers = None
            for number in range(1, len(quiz.questions) + 1):
                st.session_state.pop(f"q{number}_{pages_id}", None)
                st.session_state.pop(f"done_q{number}_{pages_id}", None)

    with st.container(horizontal=True):
        if submitted_before:
            st.button("Try again", icon=":material/replay:", on_click=retry)
        if st.button("New questions", icon=":material/autorenew:",
                     help="Make a different quiz from the same pages"):
            make_quiz(tuple(question.question for question in quiz.questions))
