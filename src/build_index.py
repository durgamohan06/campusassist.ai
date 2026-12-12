
from src.config import (
    CLEAN_DOCUMENTS_PATH,
    CHUNKS_PATH
)

from src.ingest import (
    load_documents,
    save_jsonl
)

from src.chunking import split_documents

from src.embeddings import EmbeddingModel

from src.retrieval import index_chunks


def main():

    # Step 1: Ingestion

    print("\n[1/4] Loading documents...")

    documents = load_documents()

    save_jsonl(
        documents,
        CLEAN_DOCUMENTS_PATH
    )

    print("Documents loaded:", len(documents))

    # Step 2: Chunking

    print("\n[2/4] Creating chunks...")

    chunks = split_documents(documents)

    save_jsonl(
        chunks,
        CHUNKS_PATH
    )

    print("Chunks created:", len(chunks))

    # Step 3: Embeddings

    print("\n[3/4] Generating embeddings...")

    embedding_model = EmbeddingModel()

    embeddings = embedding_model.embed_texts(

        [
            chunk["text"]
            for chunk in chunks
        ]

    )

    print("Embeddings generated:", len(embeddings))

    # Step 4: ChromaDB indexing

    print("\n[4/4] Storing in ChromaDB...")

    index_chunks(
        chunks,
        embeddings
    )

    print("\nKNOWLEDGE BASE INDEXING COMPLETED!")


if __name__ == "__main__":
    main()
