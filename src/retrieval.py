
import chromadb

from src.config import (
    VECTOR_STORE_DIR,
    CHROMA_COLLECTION_NAME,
    TOP_K,
    DISTANCE_THRESHOLD
)


def get_chroma_client():

    VECTOR_STORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    return client


def get_collection(reset=False):

    client = get_chroma_client()

    if reset:

        try:
            client.delete_collection(
                name=CHROMA_COLLECTION_NAME
            )

        except Exception:
            pass

    collection = client.get_or_create_collection(

        name=CHROMA_COLLECTION_NAME,

        metadata={
            "hnsw:space": "cosine"
        }
    )

    return client, collection


def index_chunks(chunks, embeddings):

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Each chunk must have one embedding."
        )

    client, collection = get_collection(reset=True)

    batch_size = 100

    for start in range(0, len(chunks), batch_size):

        batch_chunks = chunks[
            start:start + batch_size
        ]

        batch_embeddings = embeddings[
            start:start + batch_size
        ]

        collection.upsert(

            ids=[
                item["chunk_id"]
                for item in batch_chunks
            ],

            documents=[
                item["text"]
                for item in batch_chunks
            ],

            metadatas=[

                {
                    "document_id": item["document_id"],

                    "category": item["category"],

                    "topic": item["topic"],

                    "title": item["title"],

                    "version": item["version"],

                    "chunk_index": item["chunk_index"],

                    "source_file": item["source_file"]
                }

                for item in batch_chunks
            ],

            embeddings=batch_embeddings
        )

    print("Chunks stored:", collection.count())


def retrieve_chunks(
    collection,
    question_embedding,
    top_k=TOP_K,
    distance_threshold=DISTANCE_THRESHOLD
):

    if collection.count() == 0:
        return []

    results = collection.query(

        query_embeddings=[question_embedding],

        n_results=min(top_k, collection.count()),

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    ids = results["ids"][0]

    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]

    for chunk_id, text, metadata, distance in zip(

        ids,
        documents,
        metadatas,
        distances

    ):

        if distance <= distance_threshold:

            retrieved.append({

                "chunk_id": chunk_id,

                "text": text,

                "metadata": metadata,

                "distance": float(distance)

            })

    return retrieved
