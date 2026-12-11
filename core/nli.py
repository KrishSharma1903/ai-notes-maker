import logging
import os

log = logging.getLogger("nli")

NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
MIN_ENTAILMENT = 0.5
USE_SENTENCE_PAIRS = True
loaded = {}


def load_nli_model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(NLI_MODEL)


def nli_model():
    if "model" not in loaded:
        try:
            loaded["model"] = load_nli_model()
        except Exception as error:
            log.warning("NLI model unavailable (%s: %s); checking numbers and words only", type(error).__name__, error)
            loaded["model"] = None
    return loaded["model"]


def premises(sentences: list[str], with_pairs=USE_SENTENCE_PAIRS) -> list[str]:
    if not with_pairs:
        return list(sentences)
    return list(sentences) + [f"{first} {second}" for first, second in zip(sentences, sentences[1:])]


def best_entailment(claim: str, sentences: list[str], with_pairs=USE_SENTENCE_PAIRS) -> float | None:
    model = nli_model()
    if model is None or not sentences:
        return None
    pairs = [(premise, claim) for premise in premises(sentences, with_pairs)]
    scores = model.predict(pairs, apply_softmax=True, show_progress_bar=False)
    return float(scores[:, model.config.label2id["entailment"]].max())


def meaning_problems(claim: str, sentences: list[str]) -> list[str]:
    entailment = best_entailment(claim, sentences)
    if entailment is None or entailment >= MIN_ENTAILMENT:
        return []
    return [f"meaning not supported by source (entailment {entailment:.2f})"]
