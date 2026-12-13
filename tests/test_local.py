from core import extract, facts, ingest


def test_running_footers_are_removed(sample_pdf):
    assert not any("Revision Booklet" in page for page in ingest.read_pages(sample_pdf))


def test_passages_stay_on_one_page_and_stay_short():
    long_page = " ".join(f"Sentence number {letter} goes on for a while here." for letter in "abcdefghijklmnopqrstuvwxyz" * 3)
    chunks = ingest.chunk_pages(["Short page with a few words in it.", long_page], first_page=7)
    assert chunks[0]["page"] == 7 and {chunk["page"] for chunk in chunks[1:]} == {8} and len(chunks) > 3
    assert all(len(chunk["text"].split()) <= ingest.CHUNK_WORDS + 10 for chunk in chunks)


def test_bullets_become_separate_sentences():
    text = "Main Topic Here\n- Plants need light to grow\n- Roots take up water\n\nA hyphen-\nated word is rejoined here."
    found = ingest.sentences(text)
    assert "Plants need light to grow" in found and "Roots take up water" in found
    assert not any("Main Topic" in sentence for sentence in found)
    assert any("hyphenated" in sentence for sentence in found)


CUT_PAGES = ["Plants make their food in the leaves. The Indian Wildlife (Protection)",
             "Act was implemented in 1972 to protect habitats. Tigers live in many forests of India."]
WHOLE_SENTENCE = "The Indian Wildlife (Protection) Act was implemented in 1972 to protect habitats."


def test_a_sentence_cut_by_a_page_break_is_whole_on_both_pages():
    chunks = ingest.chunk_pages(CUT_PAGES, first_page=4)
    page_4, page_5 = chunks
    assert page_4["sentences"] == ["Plants make their food in the leaves.", WHOLE_SENTENCE]
    assert page_5["sentences"] == [WHOLE_SENTENCE, "Tigers live in many forests of India."]
    claim = "The Indian Wildlife Protection Act was implemented in 1972."
    assert facts.check(claim, page_4["text"]) == [] and facts.check(claim, page_5["text"]) == []
    whole = [sentence for sentence in extract.all_sentences(chunks) if sentence["text"] == WHOLE_SENTENCE]
    assert [sentence["page"] for sentence in whole] == [4]


def test_finished_sentences_are_not_joined_across_pages():
    pages = ["Tigers live in many forests.", "Lions live in the Gir forest.",
             'He said "forests are home to many animals."', "Rhinos live in Kaziranga."]
    assert [chunk["sentences"] for chunk in ingest.chunk_pages(pages)] == [[page] for page in pages]


def test_headings():
    assert ingest.is_heading("The Water Cycle") and ingest.is_heading("Newton's Laws of Motion")
    assert not ingest.is_heading("This is an ordinary sentence.") and not ingest.is_heading("lowercase words here")


SOURCE = "Humans have 23 pairs of chromosomes, which makes 46 chromosomes in each body cell. It costs 1,500 rupees."


def test_true_claims_pass():
    assert facts.check("Each body cell holds 46 chromosomes.", SOURCE) == []
    assert facts.check("Humans have twenty-three pairs of chromosomes.", SOURCE) == []


def test_made_up_numbers_fail_even_when_written_differently():
    assert facts.check("Humans have 24 pairs of chromosomes.", SOURCE) == ["number 24 not in source"]
    assert facts.check("Humans have fifty chromosomes.", SOURCE) == ["number 50 not in source"]


def test_number_formats_match():
    assert facts.numbers("It costs 1,500 rupees [3].") == {"1500"}
    assert facts.numbers("२३ pairs") == {"23"}
    assert facts.numbers("2.50 and 2.5") == {"2.5"}


PHOTOSYNTHESIS = ("Six molecules of carbon dioxide and six molecules of water produce one molecule of glucose "
                  "and six molecules of oxygen.")


def test_digits_inside_chemical_formulas_are_not_numbers():
    assert facts.numbers("6 CO2 + 6 H2O produce 1 glucose + 6 O2") == {"6", "1"}
    assert facts.numbers("C6H12O6, Fe2O3, Na2CO3 and (CO2).") == set()
    assert facts.numbers("Cl2, O3 and N2") == set()


def test_numbers_that_look_like_codes_are_still_numbers():
    assert facts.numbers("vitamin B12") == {"12"}
    assert facts.numbers("the H1N1 virus on A4 paper") == {"1", "4"}
    assert facts.numbers("COVID19 and a V2 rocket") == {"19", "2"}


def test_a_true_claim_with_formulas_passes():
    assert facts.check("Six CO2 and six H2O molecules yield one glucose and six O2 molecules.", PHOTOSYNTHESIS) == []


def test_a_wrong_number_next_to_a_formula_is_still_caught():
    assert facts.check("Eight CO2 and eight H2O molecules yield one glucose.", PHOTOSYNTHESIS) == [
        "number 8 not in source"]
    assert facts.check("6 CO2 + 6 H2O produce 2 glucose + 6 O2.", PHOTOSYNTHESIS) == ["number 2 not in source"]


def test_unsupported_wording_fails():
    assert "wording not supported by source" in facts.check("Quantum tunnelling powers distant stellar fusion.", SOURCE)


def test_a_claim_needs_a_source():
    assert facts.check("Anything at all.", "  ") == ["cites no valid source"]


def test_other_languages_only_check_numbers():
    assert facts.check("शरीर की कोशिका में 46 गुणसूत्र", SOURCE, same_language=False) == []
    assert facts.check("शरीर की कोशिका में 47 गुणसूत्र", SOURCE, same_language=False) == ["number 47 not in source"]


def test_terms_are_real_definitions(chunks):
    terms = {term["term"]: term for term in extract.terms(chunks)}
    assert terms["Allele"]["meaning"] == "a different version of the same gene"
    assert terms["Allele"]["page"] == 3
    assert not {"All living things", "Oxygen", "Most mutations"} & set(terms)


def test_phrases_from_textbook_sentences_are_not_terms():
    chunks = ingest.chunk_pages([
        "The answer to this is the presence of the basic unit of life in all living organisms. "
        "Inside each cell is a dense membrane bound structure called nucleus. "
        "A special membranous structure is the mesosome formed by the plasma membrane. "
        "Such a transport is an energy dependent process in which ATP is utilised. "
        "R is the normal reaction force acting on the block. "
        "The term inertia means the resistance of a body to a change in its motion."])
    assert [term["term"] for term in extract.terms(chunks)] == ["Inertia"]


def test_topics_follow_headings_and_keep_their_names(chunks):
    topics = extract.topics(chunks, 12)
    assert [topic["heading"] for topic in topics][:2] == ["The Cell", "Photosynthesis"]
    merged = extract.topics(chunks, 4)
    assert len(merged) == 4 and sum(len(topic["chunks"]) for topic in merged) == len(chunks)


def test_topics_without_headings_are_cut_where_the_subject_changes():
    def chunk(number, text):
        return {"id": number, "page": 1, "heading": "", "text": text, "sentences": [text]}

    plants = "plants roots leaves soil water sunlight growth seeds"
    trains = "trains railway stations tickets engines tracks passengers platforms"
    chunks = [chunk(number, plants) for number in range(3)] + [chunk(number + 3, trains) for number in range(3)]
    topics = extract.topics(chunks, 2)
    assert [len(topic["chunks"]) for topic in topics] == [3, 3]


def test_textrank_prefers_a_central_sentence():
    texts = ["cats chase mice", "cats chase birds", "cats chase mice and birds", "volcanoes erupt lava"]
    assert int(extract.rank(texts).argmax()) == 2


def test_key_sentences_keep_reading_order(chunks):
    pages = [sentence["page"] for sentence in extract.key_sentences(chunks, 8)]
    assert pages == sorted(pages)


def test_must_remember_puts_numbers_first(chunks):
    assert all(any(char.isdigit() or char == "=" for char in sentence["text"]) for sentence in extract.must_remember(chunks, 5))


def test_local_quiz(chunks):
    for question in extract.quiz(chunks, 10):
        assert len(set(question["options"])) == 4
        assert question["options"][question["answer_index"]].lower() in question["explanation"].lower()


def test_small_documents_dont_break_extraction():
    chunks = ingest.chunk_pages(["Osmosis is the movement of water through a thin membrane."])
    assert extract.quiz(chunks, 5) == []
    assert extract.terms(chunks)[0]["term"] == "Osmosis"
    assert extract.topics(chunks, 8)[0]["chunks"] == chunks
    assert extract.must_remember([], 3) == []


def test_a_page_pypdf_cannot_read_is_skipped_not_fatal(sample_pdf, page_3_breaks):
    pages, unreadable = ingest.read_pdf(sample_pdf)
    assert unreadable == [2] and pages[2] == "" and len(pages) == 12
    assert "Mitochondria" in pages[0]
