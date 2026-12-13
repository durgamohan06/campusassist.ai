
from src.retrieval import retrieve_chunks



class FakeCollection:

    def count(self):
        return 1

    def query(self, query_embeddings, n_results, include):
        return {
            "ids": [
                ["FAC_001_chunk_000"]
            ],
            "documents": [
                ["The campus library is in Block A."]
            ],
            "metadatas": [
                [{
                    "document_id": "FAC_001",
                    "title": "Campus Library",
                    "category": "Campus Facilities"
                }]
            ],
            "distances": [
                [0.1]
            ]
        }



def test_retrieval_returns_matching_document():

    collection = FakeCollection()

    results = retrieve_chunks(
        collection,
        [0.1, 0.2, 0.3]
    )

    assert len(results) > 0
    assert results[0]["metadata"]["document_id"] == "FAC_001"
    assert "library" in results[0]["text"].lower()
