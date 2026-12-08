import pytest

from rag_kit.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.\n\nSecond paragraph.", size=200, overlap=20) == [
        "Hello world.\n\nSecond paragraph."
    ]


def test_chunks_respect_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(20))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 50 + 2 for c in chunks)
    # consecutive chunks share text
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert right.split("\n\n")[0] in left


def test_long_paragraph_is_split_on_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_text(text, size=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].startswith("Sentence number 0")


def test_huge_word_is_hard_wrapped():
    chunks = chunk_text("x" * 1000, size=300, overlap=0)
    assert [len(c) for c in chunks] == [300, 300, 300, 100]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ") == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size=size, overlap=overlap)
