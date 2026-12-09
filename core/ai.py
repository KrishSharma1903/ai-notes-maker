import hashlib
import io
import os
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from core import prompts
from core.models import NotesDraft, QuizDraft, Transcript

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_FOLDER / ".env")

GEMINI_MODELS = [name.strip() for name in os.getenv("GEMINI_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite").split(",")]

INLINE_LIMIT = 15 * 1024 * 1024
UPLOAD_LIFETIME = 40 * 3600
uploaded_pdfs = {}


class AIError(RuntimeError):
    pass


def get_api_key():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        raise AIError("GEMINI_API_KEY is not set (add it to .env or Streamlit secrets).")
    return api_key


@lru_cache(maxsize=1)
def get_client():
    return genai.Client(
        api_key=get_api_key(),
        http_options=types.HttpOptions(timeout=180_000, retry_options=types.HttpRetryOptions(attempts=2)),
    )


def pdf_for_gemini(pdf_bytes: bytes):
    if len(pdf_bytes) <= INLINE_LIMIT:
        return types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
    pdf_id = hashlib.sha1(pdf_bytes).hexdigest()
    earlier_upload = uploaded_pdfs.get(pdf_id)
    if earlier_upload and time.time() - earlier_upload[1] < UPLOAD_LIFETIME:
        return earlier_upload[0]
    try:
        uploaded_file = get_client().files.upload(file=io.BytesIO(pdf_bytes),
                                                  config=types.UploadFileConfig(mime_type="application/pdf"))
        for _ in range(60):
            if uploaded_file.state != types.FileState.PROCESSING:
                break
            time.sleep(2)
            uploaded_file = get_client().files.get(name=uploaded_file.name)
    except Exception as error:
        raise AIError(f"Couldn't upload the PDF to Gemini: {type(error).__name__}: {str(error)[:120]}") from error
    if uploaded_file.state != types.FileState.ACTIVE:
        raise AIError("Gemini couldn't process the PDF. Try fewer pages.")
    uploaded_pdfs[pdf_id] = (uploaded_file, time.time())
    return uploaded_file


def ask_gemini(prompt: str, answer_format, temperature, pdf_bytes: bytes = None):
    settings = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=answer_format,
        temperature=temperature,
        thinking_config=types.ThinkingConfig(thinking_level="low"),
    )
    contents = [prompt] if pdf_bytes is None else [pdf_for_gemini(pdf_bytes), prompt]
    errors = []
    for model_name in GEMINI_MODELS:
        try:
            response = get_client().models.generate_content(model=model_name, contents=contents, config=settings)
            if response.parsed is not None:
                return response.parsed
            return answer_format.model_validate_json(response.text)
        except Exception as error:
            errors.append(f"{model_name}: {type(error).__name__}: {str(error)[:120]}")
    raise AIError("All Gemini models failed:\n" + "\n".join(errors))


def avoid_lines(previous) -> str:
    if not previous:
        return ""
    return "- Don't repeat or reword any of these earlier questions:\n" + "\n".join(f"  - {item}" for item in previous)


def write_notes(passages: str, detail="Balanced") -> NotesDraft:
    prompt = prompts.NOTES.format(grounding=prompts.GROUNDING, detail=prompts.DETAIL[detail], passages=passages)
    return ask_gemini(prompt, NotesDraft, temperature=0.3)


def write_quiz(passages: str, how_many=10, avoid=()) -> QuizDraft:
    prompt = prompts.QUIZ.format(n=how_many, grounding=prompts.GROUNDING,
                                 avoid=avoid_lines(avoid), passages=passages)
    return ask_gemini(prompt, QuizDraft, temperature=0.5)


def transcribe(pdf_bytes: bytes, page_count: int) -> list[str]:
    return ask_gemini(prompts.TRANSCRIBE.format(n=page_count), Transcript, temperature=0.0, pdf_bytes=pdf_bytes).pages
