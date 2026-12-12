
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHUNKS_PATH
)

from src.ingest import load_documents, save_jsonl


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    all_chunks = []

    for document in documents:

        text_chunks = splitter.split_text(
            document["text"]
        )

        for index, chunk_text in enumerate(text_chunks):

            chunk_id = (
                f'{document["document_id"]}'
                f'_chunk_{index:03d}'
            )

            chunk = {

                "chunk_id": chunk_id,

                "text": chunk_text,

                "document_id": document["document_id"],

                "category": document["category"],

                "topic": document["topic"],

                "title": document["title"],

                "version": document["version"],

                "chunk_index": index,

                "source_file": document["source_file"]
            }

            all_chunks.append(chunk)

    return all_chunks


def main():

    documents = load_documents()

    chunks = split_documents(documents)

    save_jsonl(chunks, CHUNKS_PATH)

    print("\nCHUNKING COMPLETED")

    print("Documents:", len(documents))

    print("Total chunks:", len(chunks))

    print("Chunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)

    print("Output:", CHUNKS_PATH)


if __name__ == "__main__":
    main()
