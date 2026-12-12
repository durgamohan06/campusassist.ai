
import json
import re
from pathlib import Path

from src.config import DOCUMENTS_DIR, CLEAN_DOCUMENTS_PATH, PROCESSED_DIR


def extract_metadata_and_text(markdown_text):
    metadata = {}
    content_lines = []

    for line in markdown_text.splitlines():
        clean_line = line.replace("**", "").strip()

        if ":" in clean_line:
            key, value = clean_line.split(":", 1)
            key = key.strip().lower()

            if key in ["document id", "category", "topic", "version"]:
                metadata[key.replace(" ", "_")] = value.strip()
                continue

            if key == "data type":
                continue

        content_lines.append(line)

    cleaned_text = "\n".join(content_lines).strip()

    return metadata, cleaned_text


def save_jsonl(data, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for record in data:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_documents():
    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge documents folder not found: {DOCUMENTS_DIR}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    documents = []

    markdown_files = sorted(DOCUMENTS_DIR.rglob("*.md"))

    if not markdown_files:
        raise FileNotFoundError(
            f"No Markdown files found in: {DOCUMENTS_DIR}"
        )

    for file_path in markdown_files:
        markdown_text = file_path.read_text(encoding="utf-8")

        metadata, cleaned_text = extract_metadata_and_text(markdown_text)

        if not cleaned_text:
            print(f"Skipping empty document: {file_path.name}")
            continue

        document = {
            "document_id": metadata.get("document_id", file_path.stem),
            "category": metadata.get("category", "general"),
            "topic": metadata.get("topic", "general"),
            "version": metadata.get("version", "1.0"),
            "title": file_path.stem.replace("_", " ").replace("-", " ").title(),
            "source_file": file_path.name,
            "text": cleaned_text
        }

        documents.append(document)

    save_jsonl(documents, CLEAN_DOCUMENTS_PATH)

    print("\nDOCUMENT INGESTION COMPLETED")
    print("Documents loaded:", len(documents))
    print("Output:", CLEAN_DOCUMENTS_PATH)

    return documents


if __name__ == "__main__":
    load_documents()
