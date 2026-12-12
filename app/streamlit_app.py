
import streamlit as st

from src.rag_pipeline import CampusAssistRAG


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CampusAssist AI",
    page_icon="🎓",
    layout="centered"
)


# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
        .main {
            background-color: #ffffff;
        }

        .block-container {
            padding-top: 2rem;
            max-width: 900px;
        }

        .app-subtitle {
            color: #777777;
            font-size: 16px;
            margin-bottom: 25px;
        }

        .footer {
            text-align: center;
            color: #888888;
            font-size: 13px;
            margin-top: 40px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 3. INITIALIZE RAG PIPELINE
# --------------------------------------------------

@st.cache_resource(show_spinner="Initializing CampusAssist AI...")
def load_rag_pipeline():

    return CampusAssistRAG()


try:

    rag = load_rag_pipeline()

    pipeline_ready = True

except Exception:

    rag = None

    pipeline_ready = False


# --------------------------------------------------
# 4. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# --------------------------------------------------
# 5. APPLICATION HEADER
# --------------------------------------------------

st.title("🎓 CampusAssist AI")

st.markdown(
    """
    <p class="app-subtitle">
        Your AI-powered campus information assistant.
        Ask questions about campus facilities, academics,
        examinations, student services and other university information.
    </p>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("CampusAssist AI")

    st.markdown("---")

    st.subheader("About")

    st.write(
        """
        CampusAssist AI uses Retrieval-Augmented Generation
        (RAG) to provide answers based on the available
        campus knowledge documents.
        """
    )

    st.markdown("---")

    st.subheader("System Status")

    if pipeline_ready:

        st.success("RAG pipeline initialized")

        try:
            st.caption(
                f"Knowledge base chunks: {rag.collection.count()}"
            )
        except Exception:
            st.caption("Knowledge base status unavailable")

    else:

        st.error("RAG pipeline initialization failed")

    st.markdown("---")

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.markdown("---")

    st.caption(
        "CampusAssist AI | RAG-Based Campus Information Assistant"
    )


# --------------------------------------------------
# 7. DISPLAY WELCOME MESSAGE
# --------------------------------------------------

if not st.session_state.messages:

    st.info(
        """
        Welcome to CampusAssist AI!

        Enter your campus-related question below.
        The assistant will search the knowledge base
        and generate an answer using relevant documents.
        """
    )


# --------------------------------------------------
# 8. DISPLAY PREVIOUS CONVERSATION
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display citations for assistant responses

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View Sources"):

                    for source in sources:

                        st.markdown(
                            f"**{source['title']}**"
                        )

                        st.caption(
                            f"Document ID: {source['document_id']}"
                        )

            # Display response metrics

            metrics = message.get("metrics", {})

            latency = metrics.get("latency_ms")

            retrieved_chunks = metrics.get(
                "retrieved_chunks"
            )

            if latency is not None:

                st.caption(
                    f"Response time: {latency} ms"
                )

            if retrieved_chunks is not None:

                st.caption(
                    f"Retrieved chunks: {retrieved_chunks}"
                )


# --------------------------------------------------
# 9. CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your campus...",
    disabled=not pipeline_ready
)


# --------------------------------------------------
# 10. PROCESS USER QUESTION
# --------------------------------------------------

if question:

    # Display user question

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching campus documents and generating an answer..."
        ):

            response = rag.ask(question)

        answer = response.get(
            "answer",
            "Sorry, I could not generate a response."
        )

        sources = response.get("sources", [])

        answerable = response.get(
            "answerable",
            False
        )

        metrics = response.get(
            "metrics",
            {}
        )

        # Display answer or unanswerable response

        if answerable:

            st.markdown(answer)

        else:

            st.warning(answer)

        # Display source citations

        if sources:

            with st.expander("View Sources"):

                for source in sources:

                    st.markdown(
                        f"**{source['title']}**"
                    )

                    st.caption(
                        f"Document ID: {source['document_id']}"
                    )

        # Display response metrics

        latency = metrics.get("latency_ms")

        retrieved_chunks = metrics.get(
            "retrieved_chunks"
        )

        if latency is not None:

            st.caption(
                f"Response time: {latency} ms"
            )

        if retrieved_chunks is not None:

            st.caption(
                f"Retrieved chunks: {retrieved_chunks}"
            )

        # Store assistant response in conversation history

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "metrics": metrics
            }
        )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        CampusAssist AI | Powered by RAG, ChromaDB and Gemini
    </div>
    """,
    unsafe_allow_html=True
)
