
import json
import os
import uuid

from datetime import datetime, timezone
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Monitoring log file
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "requests.jsonl"

def generate_request_id():
    """Generate a unique ID for each user request."""

    return str(uuid.uuid4())

def get_timestamp():
    """Return the current UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()

def estimate_api_cost(token_usage):
    """
    Estimate Gemini API cost using configurable
    per-million-token rates.

    Set these environment variables according to
    the pricing for your configured Gemini model:

    GEMINI_INPUT_COST_PER_1M
    GEMINI_OUTPUT_COST_PER_1M

    Values are in USD per million tokens.
    """

    if not token_usage:
        return None

    input_tokens = token_usage.get("prompt_tokens")
    output_tokens = token_usage.get("response_tokens")

    if input_tokens is None or output_tokens is None:
        return None

    try:
        input_rate = float(
            os.getenv("GEMINI_INPUT_COST_PER_1M", "0")
        )

        output_rate = float(
            os.getenv("GEMINI_OUTPUT_COST_PER_1M", "0")
        )

        if input_rate < 0 or output_rate < 0:
            return None

        input_cost = (
            input_tokens / 1_000_000
        ) * input_rate

        output_cost = (
            output_tokens / 1_000_000
        ) * output_rate

        return round(input_cost + output_cost, 8)

    except (TypeError, ValueError):
        return None

def write_request_log(log_data):
    """Append one request record to the JSONL log file."""

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with LOG_FILE.open("a", encoding="utf-8") as file:

        file.write(
            json.dumps(log_data, ensure_ascii=False) + "\n"
        )

def read_request_logs():
    """Read all available request logs."""

    if not LOG_FILE.exists():
        return []

    records = []

    with LOG_FILE.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError:
                continue

    return records

def get_monitoring_summary():
    """Calculate monitoring statistics from request logs."""

    records = read_request_logs()

    total_requests = len(records)

    successful_requests = sum(
        1 for item in records
        if item.get("status") == "success"
    )

    failed_requests = sum(
        1 for item in records
        if item.get("status") == "failed"
    )

    def average(field):

        values = [
            item[field]
            for item in records
            if isinstance(item.get(field), (int, float))
        ]

        if not values:
            return 0.0

        return round(sum(values) / len(values), 2)

    # total_input_tokens = sum(
    #     item.get("token_usage", {}).get("prompt_tokens") or 0
    #     for item in records
    # )

    # total_output_tokens = sum(
    #     item.get("token_usage", {}).get("response_tokens") or 0
    #     for item in records
    # )


    total_input_tokens = sum(
        (item.get("token_usage") or {}).get("prompt_tokens") or 0
        for item in records
    )

    total_output_tokens = sum(
        (item.get("token_usage") or {}).get("completion_tokens") or 0
        for item in records
    )


    known_costs = [
        item["estimated_cost_usd"]
        for item in records
        if isinstance(item.get("estimated_cost_usd"), (int, float))
    ]

    total_cost = (
        round(sum(known_costs), 8)
        if known_costs else None
    )

    return {
        "total_requests": total_requests,
        "successful_requests": successful_requests,
        "failed_requests": failed_requests,
        "average_latency_ms": average("total_latency_ms"),
        "average_retrieval_latency_ms": average(
            "retrieval_latency_ms"
        ),
        "average_llm_latency_ms": average(
            "llm_latency_ms"
        ),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": (
            total_input_tokens + total_output_tokens
        ),
        "total_estimated_cost_usd": total_cost
    }