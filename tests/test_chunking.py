
from src.chunking import split_documents
from src.config import CHUNK_SIZE


def create_test_document(text):

    return {
        "document_id": "FAC_001",
        "title": "Campus Library",
        "category": "Campus Facilities",
        "topic": "Library",
        "version": "1.0",
        "source_file": "campus_library.md",
        "text": text
    }


def test_split_documents_returns_chunks():

    document = create_test_document(
        "The campus library is located in Block A. "
        "It provides reading areas and study facilities. "
        "Students can access books and academic resources."
    )

    chunks = split_documents([document])

    assert len(chunks) > 0
    assert isinstance(chunks, list)


def test_chunk_contains_required_metadata():

    document = create_test_document(
        "The campus library provides books, "
        "reading areas and academic resources."
    )

    chunks = split_documents([document])

    chunk = chunks[0]

    assert chunk["document_id"] == "FAC_001"
    assert chunk["title"] == "Campus Library"
    assert chunk["category"] == "Campus Facilities"
    assert chunk["topic"] == "Library"
    assert chunk["version"] == "1.0"
    assert chunk["source_file"] == "campus_library.md"


def test_chunk_contains_unique_chunk_id():

    document = create_test_document(
        "The campus library provides academic resources."
    )

    chunks = split_documents([document])

    assert chunks[0]["chunk_id"] == "FAC_001_chunk_000"


def test_chunk_index_starts_from_zero():

    document = create_test_document(
        "The campus library provides academic resources."
    )

    chunks = split_documents([document])

    assert chunks[0]["chunk_index"] == 0


def test_long_document_generates_multiple_chunks():

    text = (
        "The campus library provides books and reading facilities. "
        "Students can access academic resources and study areas. "
    ) * 100

    document = create_test_document(text)

    chunks = split_documents([document])

    assert len(chunks) > 1


def test_chunk_size_respects_configuration():

    text = (
        "The campus library provides books and reading facilities. "
        "Students can access academic resources and study areas. "
    ) * 100

    document = create_test_document(text)

    chunks = split_documents([document])

    for chunk in chunks:

        assert len(chunk["text"]) <= CHUNK_SIZE


def test_chunk_ids_are_unique():

    text = (
        "The campus library provides books and reading facilities. "
        "Students can access academic resources and study areas. "
    ) * 100

    document = create_test_document(text)

    chunks = split_documents([document])

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_document_list():

    chunks = split_documents([])

    assert chunks == []
