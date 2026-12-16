import pytest

from src.chunking import chunk_by_section, chunk_fixed
from src.config import load_config, resolve
from src.kb import load_documents, parse_document
from src.text_utils import tokenize

DOCS = load_documents(resolve(load_config()["paths"]["kb_dir"]))
SECTION_IDS = {s.section_id for d in DOCS for s in d.sections}


def test_kb_parsed_with_unique_ids():
    ids = [s.section_id for d in DOCS for s in d.sections]
    assert len(ids) == len(set(ids))
    assert 25 <= len(DOCS) <= 32
    assert all(s.text and s.heading for d in DOCS for s in d.sections)


@pytest.mark.parametrize("raw", [
    "# без frontmatter",
    "---\ndoc_id: a\ntitle: t\ncategory: c\n---\n## без id\nтекст",
    "---\ndoc_id: a\ntitle: t\ncategory: c\n---\n## [b#s1] чужий id\nтекст",
])
def test_kb_rejects_bad_format(raw):
    with pytest.raises(ValueError):
        parse_document(raw)


def test_section_chunks_cover_all_sections_and_respect_limit():
    chunks = chunk_by_section(DOCS, max_words=60)
    assert {sid for c in chunks for sid in c.section_ids} == SECTION_IDS
    assert max(len(c.text.split()) for c in chunks) <= 60
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("size", [64, 128, 256, 512])
def test_fixed_chunks_cover_all_sections_within_one_document(size):
    chunks = chunk_fixed(DOCS, size=size, overlap=0.15)
    assert {sid for c in chunks for sid in c.section_ids} == SECTION_IDS
    for chunk in chunks:
        assert len(chunk.text.split()) <= size
        assert all(sid.startswith(chunk.doc_id + "#") for sid in chunk.section_ids)


def test_add_title_controls_context():
    chunk = chunk_by_section(DOCS)[0]
    assert chunk.indexed_text(True).startswith(chunk.title)
    assert chunk.indexed_text(False) == chunk.text


def test_tokenize_apostrophes_stopwords_and_punctuation():
    assert tokenize("Комп’ютер, комп'ютер та компʼютер!") == ["комп'ютер"] * 3
    assert tokenize("Wi-Fi не працює") == ["wi", "fi", "працює"]


def test_tokenize_prefix_stemming_keeps_numbers():
    assert tokenize("тарифи тарифом 100101", stem_prefix=5) == ["тариф", "тариф", "100101"]


def test_dense_index_works_without_faiss(monkeypatch):
    import sys

    import numpy as np

    from src.indexing import NumpyFlatIP, build_faiss

    monkeypatch.setitem(sys.modules, "faiss", None)
    index = build_faiss(np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype="float32"))
    assert isinstance(index, NumpyFlatIP) and index.ntotal == 3
    scores, ids = index.search(np.array([[0, 1]], dtype="float32"), 2)
    assert ids.tolist() == [[1, 2]]
    assert np.allclose(scores, [[1.0, 0.8]])
