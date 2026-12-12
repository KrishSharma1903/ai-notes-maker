import random
import re
from dataclasses import dataclass

from core import ai, extract, facts, ingest, nli, pdf
from core.models import Check, Line, Notes, Question, Quiz, Section, Term

TRANSCRIBE_BATCH = 10
MIN_EVIDENCE = 12
NOTES_SIZE = {"Short": (4, 12), "Balanced": (8, 24), "Detailed": (12, 40)}


@dataclass
class Document:
    chunks: list
    unread: list
    english: bool


def load(pdf_bytes: bytes, first_page: int = 1) -> Document:
    pages, unreadable = ingest.read_pdf(pdf_bytes)
    unread = []
    to_transcribe = sorted(set(ingest.pages_to_transcribe(pdf_bytes, pages)) | set(unreadable))
    for start in range(0, len(to_transcribe), TRANSCRIBE_BATCH):
        batch = to_transcribe[start:start + TRANSCRIBE_BATCH]
        try:
            texts = ai.transcribe(pdf.pick_pages(pdf_bytes, batch), len(batch))
        except ai.AIError:
            texts = []
        if len(texts) != len(batch):
            unread += [page_index + first_page for page_index in batch]
            continue
        for page_index, text in zip(batch, texts):
            pages[page_index] = text
    chunks = ingest.chunk_pages(pages, first_page)
    all_text = " ".join(chunk["text"] for chunk in chunks)
    letters = [char for char in all_text if char.isalpha()]
    english = sum(char.isascii() for char in letters) >= 0.8 * len(letters) if letters else True
    return Document(chunks, unread, english)


def number_passages(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{number}] {chunk['text']}" for number, chunk in enumerate(chunks, 1))


def cited_passages(source_numbers: list[int], evidence: list[dict]) -> list[dict]:
    return [evidence[number - 1] for number in dict.fromkeys(source_numbers) if 1 <= number <= len(evidence)]


def page_numbers(chunks: list[dict]) -> list[int]:
    return sorted({chunk["page"] for chunk in chunks})


def passage_sentences(chunks: list[dict]) -> list[str]:
    sentences = []
    for chunk in chunks:
        sentences += [sentence for sentence in chunk["sentences"] if sentence not in sentences]
    return sentences


def fact_check(claim: str, source_numbers: list[int], evidence: list[dict], english: bool,
               meaning_claim: str | None = None):
    cited = cited_passages(source_numbers, evidence)
    problems = facts.check(claim, " ".join(chunk["text"] for chunk in cited), english)
    if english and not problems:
        problems = nli.meaning_problems(meaning_claim or claim, passage_sentences(cited))
    return cited, problems


def same_word(word: str, other: str) -> bool:
    return word == other or (len(word) >= 4 and len(other) >= 4 and word[:4] == other[:4])


def names_the_answer(statement: str, option: str) -> bool:
    option_words, option_numbers = facts.content_words(option), facts.numbers(option)
    if option_words or option_numbers:
        raw_words = re.findall(r"[a-z][a-z-]+", facts.normalise(statement))
        statement_words = set(raw_words) | {facts.stem(word) for word in raw_words}
        words_found = all(any(same_word(word, other) for other in statement_words) for word in option_words)
        return words_found and option_numbers <= facts.numbers(statement)
    option = option.strip().rstrip(".")
    return bool(option) and re.search(rf"(?<!\w){re.escape(option)}(?!\w)", statement, re.I) is not None


PASSAGE_REFERENCE = re.compile(r"\bpassages?\s+\[?\d+\]?(?:\s*(?:,|and|&)\s*\[?\d+\]?)*", re.I)


def without_passage_numbers(text: str) -> str:
    """'Passage 3 says ...' -> 'The text says ...': passage numbers mean nothing to the reader."""
    def replace(match):
        words = "the pages" if match.group(0).lower().startswith("passages") else "the text"
        before = text[:match.start()].rstrip()
        return words.capitalize() if not before or before[-1] in ".!?" else words
    return PASSAGE_REFERENCE.sub(replace, text)


def meaning_check_status(english: bool) -> str:
    if not english:
        return "not English"
    return "on" if nli.nli_model() is not None else "unavailable"


def pick_evidence(document: Document, topic_count: int, limit: int) -> list[dict]:
    topics = extract.topics(document.chunks, min(topic_count, limit))
    per_topic = limit // len(topics)
    picked = []
    for topic in topics:
        scores = extract.rank([chunk["text"] for chunk in topic["chunks"]])
        best = sorted(range(len(scores)), key=lambda index: -scores[index])[:per_topic]
        picked += [topic["chunks"][index] for index in sorted(best)]
    return picked


def offline_check(reason: str) -> Check:
    return Check(mode="offline", reason=reason)


def to_lines(sentences: list[dict]) -> list[Line]:
    return [Line(text=sentence["text"], pages=[sentence["page"]]) for sentence in sentences]


def offline_notes(document: Document, topic_count: int, check: Check) -> Notes:
    sections = [Section(heading=topic["heading"], points=to_lines(extract.key_sentences(topic["chunks"], 4)))
                for topic in extract.topics(document.chunks, topic_count)]
    terms = [Term(term=term["term"], meaning=term["meaning"], pages=[term["page"]])
             for term in extract.terms(document.chunks)[:12]]
    summary = " ".join(sentence["text"] for sentence in extract.key_sentences(document.chunks, 2))
    return Notes(title="Revision notes", summary=summary, sections=sections, key_terms=terms,
                 remember=to_lines(extract.must_remember(document.chunks, 5)), check=check)


def make_notes(document: Document, detail="Balanced") -> Notes:
    topic_count, limit = NOTES_SIZE[detail]
    evidence = pick_evidence(document, topic_count, limit)
    try:
        draft = ai.write_notes(number_passages(evidence), detail)
    except ai.AIError as error:
        return offline_notes(document, topic_count, offline_check(str(error)))

    check = Check(passages=len(evidence), meaning_check=meaning_check_status(document.english))

    def verified(point) -> Line:
        cited, problems = fact_check(point.text, point.sources, evidence, document.english)
        if not problems:
            check.passed += 1
            return Line(text=point.text, pages=page_numbers(cited))
        check.replaced += 1
        replacement = extract.best_sentence(point.text, cited or evidence)
        return Line(text=replacement["text"], pages=[replacement["page"]])

    sections = [Section(heading=section.heading, points=[verified(point) for point in section.points])
                for section in draft.sections]
    remember = [verified(point) for point in draft.remember]
    terms = []
    for term in draft.key_terms:
        cited, problems = fact_check(f"{term.term} {term.meaning}", term.sources, evidence, document.english,
                                     meaning_claim=f"{term.term}: {term.meaning}")
        if problems:
            check.replaced += 1
        else:
            check.passed += 1
            terms.append(Term(term=term.term, meaning=term.meaning, pages=page_numbers(cited)))

    evidence_text = " ".join(chunk["text"] for chunk in evidence)
    summary = draft.summary
    if facts.check(summary, evidence_text, same_language=False):
        check.replaced += 1
        summary = " ".join(sentence["text"] for sentence in extract.key_sentences(document.chunks, 2))
    return Notes(title=draft.title, summary=summary, sections=sections, key_terms=terms, remember=remember,
                 check=check)


def well_formed(question) -> bool:
    return len(question.options) == 4 and 0 <= question.answer_index < 4 and len(set(question.options)) == 4


def offline_questions(document: Document, how_many: int, avoid=()) -> list[Question]:
    return [Question(topic="From your PDF", pages=[item["page"]],
                     **{field: item[field] for field in ("question", "options", "answer_index", "explanation")})
            for item in extract.quiz(document.chunks, how_many, avoid)]


def make_quiz(document: Document, how_many=10, avoid=()) -> Quiz:
    evidence = pick_evidence(document, 8, min(40, max(MIN_EVIDENCE, how_many * 2)))
    try:
        draft = ai.write_quiz(number_passages(evidence), how_many, avoid)
    except ai.AIError as error:
        return Quiz(questions=offline_questions(document, how_many, avoid), check=offline_check(str(error)))

    check, questions = Check(passages=len(evidence), meaning_check=meaning_check_status(document.english)), []
    for question in draft.questions:
        if not well_formed(question) or not names_the_answer(question.answer_statement,
                                                             question.options[question.answer_index]):
            check.replaced += 1
            continue
        correct = question.options[question.answer_index]
        cited, problems = fact_check(question.answer_statement, question.sources, evidence, document.english)
        problems += facts.check(PASSAGE_REFERENCE.sub(" ", question.explanation),
                                " ".join(chunk["text"] for chunk in cited), same_language=False)
        if problems:
            check.replaced += 1
            continue
        check.passed += 1
        random.Random(question.question).shuffle(question.options)
        questions.append(Question(question=question.question, options=question.options,
                                  answer_index=question.options.index(correct),
                                  explanation=without_passage_numbers(question.explanation),
                                  topic=question.topic, pages=page_numbers(cited)))
    questions_so_far = {question.question for question in questions}
    questions += [question for question in offline_questions(document, how_many, avoid)
                  if question.question not in questions_so_far][:max(0, how_many - len(questions))]
    return Quiz(questions=questions[:how_many], check=check)
