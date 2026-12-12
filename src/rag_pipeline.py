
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

        start_time = time.perf_counter()

        valid, message = validate_question(question)

        if not valid:

            result = AssistantResponse(

                answer=message,

                sources=[],

                confidence=1.0,

                answerable=False

            )

            return {

                **result.model_dump(),

                "metrics": {

                    "latency_ms": round(
                        (time.perf_counter() - start_time) * 1000,
                        2
                    ),

                    "retrieved_chunks": 0,

                    "token_usage": None

                }

            }

        try:

            # 1. Generate question embedding

            question_embedding = (
                self.embedding_model.embed_query(question)
            )

            # 2. Retrieve relevant chunks

            retrieved = retrieve_chunks(

                self.collection,

                question_embedding

            )

            token_usage = None

            # 3. Handle missing relevant context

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

                # 4. Generate answer using Gemini

                result, token_usage = generate_answer(

                    question,

                    retrieved

                )

                # 5. Validate citations against retrieved documents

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

            # 7. Calculate latency

            latency_ms = round(

                (time.perf_counter() - start_time) * 1000,

                2

            )

            # 8. Record monitoring information

            logging.info(

                "RAG request completed | "
                "chunks=%s | latency=%s ms | tokens=%s",

                len(retrieved),

                latency_ms,

                token_usage

            )

            return {

                **result.model_dump(),

                "metrics": {

                    "latency_ms": latency_ms,

                    "retrieved_chunks": len(retrieved),

                    "token_usage": token_usage

                }

            }

        except Exception as error:

            logging.exception("RAG pipeline failed")

            return {

                "answer": (
                    "An internal processing error occurred. "
                    "Please try again."
                ),

                "sources": [],

                "confidence": 0.0,

                "answerable": False,

                "metrics": {

                    "latency_ms": round(
                        (time.perf_counter() - start_time) * 1000,
                        2
                    ),

                    "retrieved_chunks": 0,

                    "token_usage": None,

                    "error": str(error)

                }

            }
