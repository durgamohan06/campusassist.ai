
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rag_pipeline import CampusAssistRAG


EVALUATION_FILE = ROOT_DIR / "data/raw/evaluation/evaluation_questions.json"
OUTPUT_DIR = ROOT_DIR / "data/processed/evaluation"

OUTPUT_JSON = OUTPUT_DIR / "answer_results.json"
OUTPUT_CSV = OUTPUT_DIR / "answer_results.csv"


def normalize_tokens(text):
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def calculate_token_f1(expected, actual):
    """Calculate token-overlap F1 as a rough correctness proxy."""
    expected_tokens = normalize_tokens(expected)
    actual_tokens = normalize_tokens(actual)

    if not expected_tokens or not actual_tokens:
        return 0.0

    expected_counts = {}
    actual_counts = {}

    for token in expected_tokens:
        expected_counts[token] = expected_counts.get(token, 0) + 1

    for token in actual_tokens:
        actual_counts[token] = actual_counts.get(token, 0) + 1

    common = sum(
        min(count, actual_counts.get(token, 0))
        for token, count in expected_counts.items()
    )

    precision = common / len(actual_tokens)
    recall = common / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def calculate_answer_metrics(item, response):
    expected_answerable = item.get("answerable", True)
    predicted_answerable = response.get("answerable", False)

    expected_sources = set(item.get("expected_sources", []))

    cited_sources = {
        source.get("document_id")
        for source in response.get("sources", [])
        if source.get("document_id")
    }

    answer = response.get("answer", "")
    expected_answer = item.get("expected_answer", "")

    if expected_answerable:
        correctness = calculate_token_f1(
            expected_answer,
            answer,
        )

        expected_tokens = set(normalize_tokens(expected_answer))
        actual_tokens = set(normalize_tokens(answer))

        relevance = (
            len(expected_tokens & actual_tokens) / len(expected_tokens)
            if expected_tokens else 0.0
        )

        if cited_sources:
            citation_accuracy = (
                len(cited_sources & expected_sources) / len(cited_sources)
            )
        else:
            citation_accuracy = 0.0

    else:
        # Expected answer is abstention; answer text similarity is not meaningful.
        correctness = None
        relevance = None

        citation_accuracy = (
            1.0 if not cited_sources else 0.0
        )

    abstention_accuracy = (
        1.0 if expected_answerable == predicted_answerable else 0.0
    )

    return {
        "correctness_proxy": correctness,
        "relevance_proxy": relevance,
        "citation_accuracy": citation_accuracy,
        "abstention_accuracy": abstention_accuracy,
        "expected_answerable": expected_answerable,
        "predicted_answerable": predicted_answerable,
        "expected_sources": sorted(expected_sources),
        "cited_sources": sorted(cited_sources),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    print(f"Loaded {len(questions)} evaluation questions.")

    rag = CampusAssistRAG()

    results = []

    for index, item in enumerate(questions, start=1):
        print(f"\n[{index}/{len(questions)}] Evaluating {item['id']}")

        start_time = time.perf_counter()

        try:
            response = rag.ask(item["question"])

            metrics = calculate_answer_metrics(
                item,
                response,
            )

            result = {
                "id": item["id"],
                "question": item["question"],
                "category": item.get("category", ""),
                "question_type": item.get("question_type", ""),
                "expected_answer": item.get("expected_answer", ""),
                "generated_answer": response.get("answer", ""),
                **metrics,
                "faithfulness_manual": "",
                "faithfulness_notes": "",
                "latency_ms": response.get("metrics", {}).get("latency_ms"),
                "error": response.get("metrics", {}).get("error", ""),
            }

        except Exception as error:
            result = {
                "id": item["id"],
                "question": item["question"],
                "category": item.get("category", ""),
                "question_type": item.get("question_type", ""),
                "expected_answer": item.get("expected_answer", ""),
                "generated_answer": "",
                "correctness_proxy": None,
                "relevance_proxy": None,
                "citation_accuracy": None,
                "abstention_accuracy": None,
                "expected_answerable": item.get("answerable", True),
                "predicted_answerable": None,
                "expected_sources": item.get("expected_sources", []),
                "cited_sources": [],
                "faithfulness_manual": "",
                "faithfulness_notes": "",
                "latency_ms": round(
                    (time.perf_counter() - start_time) * 1000, 2
                ),
                "error": str(error),
            }

        results.append(result)

        print("Answer:", result["generated_answer"][:180])

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    fieldnames = list(results[0].keys()) if results else []

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            row = result.copy()

            for key in ("expected_sources", "cited_sources"):
                row[key] = ", ".join(row[key])

            writer.writerow(row)

    print("\n========== ANSWER EVALUATION ==========")
    print(f"Questions processed: {len(results)}")
    print(f"JSON saved to: {OUTPUT_JSON}")
    print(f"CSV saved to : {OUTPUT_CSV}")
    print("\nFaithfulness must be reviewed manually in the CSV.")


if __name__ == "__main__":
    main()
