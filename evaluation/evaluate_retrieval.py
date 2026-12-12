
import csv
import json
import sys
from pathlib import Path

# Make the project root importable when this script is run directly.
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DOCUMENTS_DIR,
    DISTANCE_THRESHOLD,
    EMBEDDING_MODEL_NAME,
    TOP_K,
)
from src.embeddings import EmbeddingModel
from src.retrieval import get_collection, retrieve_chunks


EVALUATION_FILE = ROOT_DIR / "data/raw/evaluation/evaluation_questions.json"
OUTPUT_DIR = ROOT_DIR / "data/processed/evaluation"

OUTPUT_JSON = OUTPUT_DIR / "retrieval_results.json"
OUTPUT_CSV = OUTPUT_DIR / "retrieval_results.csv"


def load_questions():
    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def unique_document_ids(retrieved_chunks):
    """Return unique document IDs while preserving retrieval order."""
    document_ids = []
    seen = set()

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata", {})
        document_id = metadata.get("document_id")

        if document_id and document_id not in seen:
            seen.add(document_id)
            document_ids.append(document_id)

    return document_ids


def calculate_metrics(retrieved_ids, expected_ids, k=5):
    retrieved_at_k = retrieved_ids[:k]

    expected_set = set(expected_ids)
    retrieved_set = set(retrieved_at_k)

    if not expected_set:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "reciprocal_rank": None,
        }

    relevant_retrieved = len(retrieved_set & expected_set)

    precision = relevant_retrieved / k
    recall = relevant_retrieved / len(expected_set)

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved_at_k, start=1):
        if document_id in expected_set:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_questions()

    print(f"Loaded {len(questions)} evaluation questions.")

    embedding_model = EmbeddingModel()
    client, collection = get_collection()

    if collection.count() == 0:
        raise RuntimeError(
            "The ChromaDB collection is empty. "
            "Run python -m src.build_index first."
        )

    results = []

    for index, item in enumerate(questions, start=1):
        question_id = item["id"]
        question = item["question"]
        expected_ids = item.get("expected_sources", [])

        print(f"[{index}/{len(questions)}] Evaluating {question_id}")

        if not item.get("answerable", True) or not expected_ids:
            results.append({
                "id": question_id,
                "question": question,
                "expected_sources": expected_ids,
                "retrieved_sources": [],
                "precision_at_5": None,
                "recall_at_5": None,
                "mrr": None,
                "status": "Skipped: no expected relevant sources",
            })
            continue

        question_embedding = embedding_model.embed_query(question)

        retrieved_chunks = retrieve_chunks(
            collection,
            question_embedding,
            top_k=TOP_K,
            distance_threshold=DISTANCE_THRESHOLD,
        )

        retrieved_ids = unique_document_ids(retrieved_chunks)

        metrics = calculate_metrics(
            retrieved_ids,
            expected_ids,
            k=TOP_K,
        )

        results.append({
            "id": question_id,
            "question": question,
            "expected_sources": expected_ids,
            "retrieved_sources": retrieved_ids[:TOP_K],
            "precision_at_5": metrics["precision_at_k"],
            "recall_at_5": metrics["recall_at_k"],
            "mrr": metrics["reciprocal_rank"],
            "status": "Evaluated",
        })

    evaluated = [
        result for result in results
        if result["status"] == "Evaluated"
    ]

    if not evaluated:
        raise RuntimeError("No answerable questions were evaluated.")

    summary = {
        "total_questions": len(questions),
        "evaluated_questions": len(evaluated),
        "top_k": TOP_K,
        "precision_at_5": sum(
            item["precision_at_5"] for item in evaluated
        ) / len(evaluated),
        "recall_at_5": sum(
            item["recall_at_5"] for item in evaluated
        ) / len(evaluated),
        "mrr": sum(
            item["mrr"] for item in evaluated
        ) / len(evaluated),
    }

    report = {
        "summary": summary,
        "results": results,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "id",
                "question",
                "expected_sources",
                "retrieved_sources",
                "precision_at_5",
                "recall_at_5",
                "mrr",
                "status",
            ],
        )

        writer.writeheader()

        for result in results:
            row = result.copy()
            row["expected_sources"] = ", ".join(row["expected_sources"])
            row["retrieved_sources"] = ", ".join(row["retrieved_sources"])
            writer.writerow(row)

    print("\n========== RETRIEVAL EVALUATION ==========")
    print(f"Evaluated questions : {summary['evaluated_questions']}")
    print(f"Precision@5         : {summary['precision_at_5']:.2%}")
    print(f"Recall@5            : {summary['recall_at_5']:.2%}")
    print(f"MRR                 : {summary['mrr']:.4f}")
    print(f"\nJSON saved to: {OUTPUT_JSON}")
    print(f"CSV saved to : {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
