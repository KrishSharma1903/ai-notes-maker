import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFINITION = re.compile(
    r"^(an?\s+|the\s+)?([\w'-]+(?:\s+[\w'-]+){0,2}?)\s+"
    r"(is (?:a|an|the)|are the|is defined as|refers to|means)\s+(.{15,200})$", re.I)
NOT_A_TERM = {"this", "these", "that", "those", "it", "they", "there", "here", "he", "she", "we", "what", "which",
              "all", "most", "some", "many", "each", "every", "only", "about", "one", "two", "three", "another",
              "such", "who", "whose", "inside", "answer", "thus", "hence", "also", "if", "then", "shown"}
NOT_A_TERM_START = {"special", "important", "main", "major", "typical", "other", "new", "first", "second", "next"}


def rank(texts: list[str], damping=0.85, steps=30) -> np.ndarray:
    if len(texts) < 2:
        return np.ones(len(texts))
    try:
        graph = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform(texts))
    except ValueError:
        return np.ones(len(texts))
    np.fill_diagonal(graph, 0)
    totals = graph.sum(axis=0)
    graph = graph / np.where(totals == 0, 1, totals)
    scores = np.ones(len(texts)) / len(texts)
    for _ in range(steps):
        scores = (1 - damping) / len(texts) + damping * graph @ scores
    return scores


def all_sentences(chunks: list[dict]) -> list[dict]:
    sentences, seen = [], set()
    for chunk in chunks:
        for sentence in chunk["sentences"]:
            if sentence not in seen:
                seen.add(sentence)
                sentences.append({"text": sentence, "page": chunk["page"], "chunk": chunk["id"]})
    return sentences


def key_sentences(chunks: list[dict], how_many: int) -> list[dict]:
    sentences = all_sentences(chunks)
    scores = rank([sentence["text"] for sentence in sentences])
    best = sorted(np.argsort(scores)[::-1][:how_many])
    return [sentences[index] for index in best]


def topics(chunks: list[dict], how_many: int) -> list[dict]:
    groups = []
    for chunk in chunks:
        if groups and chunk["heading"] == groups[-1][0]["heading"]:
            groups[-1].append(chunk)
        else:
            groups.append([chunk])
    if not 2 <= len(groups) <= how_many * 2:
        groups = cut_by_similarity(chunks, how_many)
    while len(groups) > how_many:
        smallest = min(range(1, len(groups)), key=lambda index: len(groups[index]))
        groups[smallest - 1] += groups.pop(smallest)
    return [{"heading": topic_heading(group), "chunks": group} for group in groups]


def topic_heading(group: list[dict]) -> str:
    headings = list(dict.fromkeys(chunk["heading"] for chunk in group if chunk["heading"]))
    return " and ".join(headings[:2]) or name_from_phrases(group)


def cut_by_similarity(chunks: list[dict], how_many: int) -> list[list[dict]]:
    if len(chunks) < 2 or how_many < 2:
        return [list(chunks)]
    vectors = TfidfVectorizer(stop_words="english").fit_transform([chunk["text"] for chunk in chunks])
    alike = [cosine_similarity(vectors[index], vectors[index + 1])[0, 0] for index in range(len(chunks) - 1)]
    cuts = sorted(np.argsort(alike)[:how_many - 1] + 1)
    edges = [0, *map(int, cuts), len(chunks)]
    return [list(chunks[start:end]) for start, end in zip(edges, edges[1:])]


def name_from_phrases(group: list[dict]) -> str:
    try:
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(2, 2))
        weights = tfidf.fit_transform(chunk["text"] for chunk in group).sum(axis=0).A1
        return tfidf.get_feature_names_out()[weights.argmax()].title()
    except ValueError:
        return "Key ideas"


def terms(chunks: list[dict]) -> list[dict]:
    found = {}
    for sentence in all_sentences(chunks):
        match = DEFINITION.match(sentence["text"].rstrip("."))
        if not match:
            continue
        _, term, verb, meaning = (part.strip() if part else "" for part in match.groups())
        term = re.sub(r"^term\s+", "", term, flags=re.I)  # "The term inertia is ..."
        words = term.lower().split()
        if (not words or NOT_A_TERM & set(words) or words[0] in NOT_A_TERM_START or term.lower() in found
                or len(term) < 3 or re.search(r"\d", term)):
            continue
        found[term.lower()] = {"term": term[0].upper() + term[1:], "meaning": meaning_without_term(verb, meaning),
                               "sentence": sentence["text"], "page": sentence["page"], "chunk": sentence["chunk"]}
    return list(found.values())


def meaning_without_term(verb: str, rest: str) -> str:
    verb_words = verb.lower().split()
    return f"{verb_words[-1]} {rest}" if verb_words[-1] in ("a", "an", "the") else rest


def must_remember(chunks: list[dict], how_many: int) -> list[dict]:
    sentences = all_sentences(chunks)
    if not sentences:
        return []
    scores = rank([sentence["text"] for sentence in sentences])
    order = sorted(range(len(sentences)),
                   key=lambda index: (not re.search(r"\d|=", sentences[index]["text"]), -scores[index]))
    return [sentences[index] for index in order[:how_many]]


def quiz(chunks: list[dict], how_many: int, avoid=()) -> list[dict]:
    defined_terms = terms(chunks)
    questions = []
    for term in defined_terms:
        other_terms = [other["term"] for other in defined_terms if other is not term]
        if len(other_terms) < 3:
            break
        shuffler = random.Random(term["term"])
        options = [term["term"], *shuffler.sample(other_terms, 3)]
        shuffler.shuffle(options)
        question = f"Which term does this describe: {term['meaning']}?"
        if question not in set(avoid):
            questions.append({"question": question, "options": options, "answer_index": options.index(term["term"]),
                              "explanation": term["sentence"], "page": term["page"], "chunk": term["chunk"]})
    return questions[:how_many]


def best_sentence(claim: str, chunks: list[dict]) -> dict | None:
    sentences = all_sentences(chunks)
    if not sentences:
        return None
    texts = [sentence["text"] for sentence in sentences]
    try:
        vectors = TfidfVectorizer(stop_words="english").fit_transform([claim, *texts])
    except ValueError:
        return sentences[0]
    return sentences[int(cosine_similarity(vectors[0], vectors[1:])[0].argmax())]
