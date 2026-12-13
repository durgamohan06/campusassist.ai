
import logging
import time

from src.embeddings import EmbeddingModel

from src.retrieval import (
    get_collection,
    retrieve_chunks
)

from src.llm import generate_answer

from src.schemas import AssistantResponse

from src.security import validate_question

from src.monitoring import (
    generate_request_id,
    get_timestamp,
    estimate_api_cost,
    write_request_log
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

class CampusAssistRAG:

    def __init__(self):

        print("Initializing CampusAssist RAG...")

        self.embedding_model = EmbeddingModel()

        self.client, self.collection = get_collection()

        print(
            "ChromaDB chunks:",
            self.collection.count()
        )

    def ask(self, question):

        # Start request-level monitoring
        start_time = time.perf_counter()

        request_id = generate_request_id()
        timestamp = get_timestamp()

        query_length = (
            len(question)
            if isinstance(question, str)
            else 0
        )

        retrieved = []
        retrieval_latency_ms = 0.0
        llm_latency_ms = 0.0
        token_usage = None
        estimated_cost = None

        status = "failed"

        try:

            # 1. Validate the user question
            valid, message = validate_question(question)

            if not valid:

                result = AssistantResponse(
                    answer=message,
                    sources=[],
                    confidence=1.0,
                    answerable=False
                )

                return self._finish_request(
                    result,
                    request_id,
                    timestamp,
                    query_length,
                    start_time,
                    retrieval_latency_ms,
                    llm_latency_ms,
                    retrieved,
                    token_usage,
                    estimated_cost,
                    "failed"
                )

            # 2. Generate question embedding and retrieve chunks
            retrieval_start = time.perf_counter()

            question_embedding = (
                self.embedding_model.embed_query(question)
            )

            retrieved = retrieve_chunks(
                self.collection,
                question_embedding
            )

            retrieval_latency_ms = round(
                (time.perf_counter() - retrieval_start) * 1000,
                2
            )

            # 3. Handle missing context
            if not retrieved:

                result = AssistantResponse(
                    answer=(
                        "The available knowledge base "
                        "does not contain sufficient "
                        "information to answer this question."
                    ),
                    sources=[],
                    confidence=0.0,
                    answerable=False
                )

            else:

                # 4. Generate answer and measure LLM latency
                llm_start = time.perf_counter()

                result, token_usage = generate_answer(
                    question,
                    retrieved
                )

                llm_latency_ms = round(
                    (time.perf_counter() - llm_start) * 1000,
                    2
                )

                # 5. Validate generated citations
                allowed_sources = {
                    item["metadata"]["document_id"]:
                    item["metadata"]["title"]
                    for item in retrieved
                }

                safe_sources = []
                seen = set()

                for source in result.sources:

                    doc_id = source.document_id

                    if (
                        doc_id in allowed_sources
                        and doc_id not in seen
                    ):

                        safe_sources.append({
                            "document_id": doc_id,
                            "title": allowed_sources[doc_id]
                        })

                        seen.add(doc_id)

                # 6. Prevent unsupported citations
                if result.answerable and not safe_sources:

                    result = AssistantResponse(
                        answer=(
                            "The available knowledge base "
                            "does not contain sufficient "
                            "verified information."
                        ),
                        sources=[],
                        confidence=0.0,
                        answerable=False
                    )

                else:

                    result = AssistantResponse(
                        answer=result.answer,
                        sources=(
                            safe_sources
                            if result.answerable else []
                        ),
                        confidence=result.confidence,
                        answerable=result.answerable
                    )

            # 7. Estimate API cost
            estimated_cost = estimate_api_cost(token_usage)

            # 8. Mark request as completed
            status = "success"

            return self._finish_request(
                result,
                request_id,
                timestamp,
                query_length,
                start_time,
                retrieval_latency_ms,
                llm_latency_ms,
                retrieved,
                token_usage,
                estimated_cost,
                status
            )

        except Exception as error:

            logging.exception(
                "RAG pipeline failed | request_id=%s",
                request_id
            )

            result = AssistantResponse(
                answer=(
                    "An internal processing error occurred. "
                    "Please try again."
                ),
                sources=[],
                confidence=0.0,
                answerable=False
            )

            return self._finish_request(
                result,
                request_id,
                timestamp,
                query_length,
                start_time,
                retrieval_latency_ms,
                llm_latency_ms,
                retrieved,
                token_usage,
                estimated_cost,
                "failed",
                error=str(error)
            )

    def _finish_request(
        self,
        result,
        request_id,
        timestamp,
        query_length,
        start_time,
        retrieval_latency_ms,
        llm_latency_ms,
        retrieved,
        token_usage,
        estimated_cost,
        status,
        error=None
    ):

        # Calculate total processing time
        total_latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        # Prepare monitoring record
        log_data = {

            "request_id": request_id,

            "timestamp": timestamp,

            "query_length": query_length,

            "retrieved_chunks": len(retrieved),

            "retrieval_latency_ms": retrieval_latency_ms,

            "llm_latency_ms": llm_latency_ms,

            "total_latency_ms": total_latency_ms,

            "token_usage": token_usage,

            "estimated_cost_usd": estimated_cost,

            "status": status

        }

        if error:
            log_data["error"] = error

        # Save monitoring record
        try:

            write_request_log(log_data)

            logging.info(
                "Request completed | ID=%s | Status=%s | "
                "Retrieval=%s ms | LLM=%s ms | Total=%s ms",
                request_id,
                status,
                retrieval_latency_ms,
                llm_latency_ms,
                total_latency_ms
            )

        except Exception:

            logging.exception(
                "Could not save monitoring log | request_id=%s",
                request_id
            )

        # Return answer and monitoring metrics
        metrics = {
            "request_id": request_id,
            "timestamp": timestamp,
            "query_length": query_length,
            "retrieval_latency_ms": retrieval_latency_ms,
            "llm_latency_ms": llm_latency_ms,
            "latency_ms": total_latency_ms,
            "retrieved_chunks": len(retrieved),
            "token_usage": token_usage,
            "estimated_cost_usd": estimated_cost,
            "status": status
        }

        if error:
            metrics["error"] = error

        return {
            **result.model_dump(),
            "metrics": metrics
        }