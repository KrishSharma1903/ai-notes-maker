from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["ai", "offline"]
MeaningCheck = Literal["", "on", "unavailable", "not English"]


class PointDraft(BaseModel):
    text: str = Field(description="One short line, one idea, no filler")
    sources: list[int] = Field(description="Numbers of the passages this comes from")


class SectionDraft(BaseModel):
    heading: str = Field(description="Short topic heading, e.g. 'Causes of the French Revolution'")
    points: list[PointDraft] = Field(description="3-6 short bullet points")


class TermDraft(BaseModel):
    term: str
    meaning: str = Field(description="One-line plain-English definition")
    sources: list[int]


class NotesDraft(BaseModel):
    title: str = Field(description="Title of the material")
    summary: str = Field(description="2-3 sentence overview of what the material covers")
    sections: list[SectionDraft]
    key_terms: list[TermDraft]
    remember: list[PointDraft] = Field(description="3-5 must-remember facts, formulas or exam points")


class QuestionDraft(BaseModel):
    question: str
    options: list[str] = Field(description="Exactly 4 answer options, without letters like 'A)'")
    answer_index: int = Field(description="0-based index of the correct option")
    answer_statement: str = Field(description="The correct answer as one short plain sentence (under 30 words) "
                                              "that contains the correct option's words, e.g. "
                                              "'Mitochondria release energy from food.'")
    explanation: str = Field(description="One or two sentences on why the answer is correct, "
                                         "without passage numbers")
    topic: str
    sources: list[int]


class QuizDraft(BaseModel):
    questions: list[QuestionDraft]


class Transcript(BaseModel):
    pages: list[str] = Field(description="The text of each page, in order, one entry per page")


class Line(BaseModel):
    text: str
    pages: list[int] = []


class Section(BaseModel):
    heading: str
    points: list[Line]


class Term(BaseModel):
    term: str
    meaning: str
    pages: list[int] = []


class Check(BaseModel):
    mode: Mode = "ai"
    passed: int = 0
    replaced: int = 0
    passages: int = 0
    reason: str = ""
    meaning_check: MeaningCheck = ""


class Notes(BaseModel):
    title: str
    summary: str
    sections: list[Section]
    key_terms: list[Term]
    remember: list[Line]
    check: Check = Check()


class Question(BaseModel):
    question: str
    options: list[str]
    answer_index: int
    explanation: str
    topic: str
    pages: list[int] = []


class Quiz(BaseModel):
    questions: list[Question]
    check: Check = Check()
