from groundedrag.chunking import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("Hello world.", source="a.txt", chunk_size=800, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].source == "a.txt"


def test_empty_text_no_chunks():
    assert chunk_text("   \n\n  ", source="a.txt") == []


def test_long_paragraphs_split_into_multiple_chunks():
    para = "Sentence. " * 200  # long single paragraph
    chunks = chunk_text(para, source="b.txt", chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)


def test_overlap_must_be_smaller_than_chunk_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("text", source="a.txt", chunk_size=100, overlap=100)


def test_chunk_ids_increment():
    para = "Sentence. " * 200
    chunks = chunk_text(para, source="b.txt", chunk_size=300, overlap=50)
    ids = [c.chunk_id for c in chunks]
    assert ids == list(range(len(chunks)))
