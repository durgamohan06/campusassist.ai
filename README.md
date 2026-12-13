# CampusAssist AI – Evaluated RAG-Based Campus Helpdesk Assistant

An AI-powered campus helpdesk assistant that uses **Retrieval-Augmented Generation (RAG)** to answer campus-related questions using a structured knowledge base and provide relevant source citations.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/LLM-Gemini-4285F4?logo=google" alt="Gemini"/>
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Vector%20Database-ChromaDB-orange" alt="ChromaDB"/>
  <img src="https://img.shields.io/badge/Testing-Pytest-0A9EDC?logo=pytest" alt="Pytest"/>
  <img src="https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker" alt="Docker"/>
</p>

---

## 1. Project Overview

Students frequently need information about campus facilities, academic procedures, examination guidelines, library services, IT support and other campus-related activities.

This information may be distributed across multiple documents, making it difficult and time-consuming to find accurate answers.

**CampusAssist AI** addresses this problem by providing a centralized question-answering interface. Users can ask questions in natural language and receive context-based answers generated from a synthetic campus knowledge base.

The application uses semantic retrieval to identify relevant document sections and passes the retrieved context to Google's Gemini model to generate answers with supporting source references.

### Project Details

| Field | Details |
|---|---|
| Project Name | CampusAssist AI |
| Project Type | AI/ML – Generative AI |
| Project Category | Retrieval-Augmented Generation |
| Language | Python |
| LLM | Google Gemini |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| User Interface | Streamlit |
| Testing | Pytest |
| Deployment | Docker |
| Dataset | Synthetic campus knowledge documents |

---

## 2. Key Features

- **Natural Language Question Answering:** Ask campus-related questions using everyday language.
- **Retrieval-Augmented Generation:** Generate answers using relevant information retrieved from the knowledge base.
- **Semantic Search:** Retrieve relevant document chunks using sentence embeddings and vector similarity.
- **Source Citations:** Display document references supporting generated answers.
- **Structured Responses:** Validate assistant responses using Pydantic schemas.
- **Unsupported Question Handling:** Avoid generating unsupported answers when sufficient information is unavailable.
- **Security Guardrails:** Validate user inputs and protect against prompt injection attempts.
- **Evaluation Framework:** Evaluate retrieval performance and answer quality separately.
- **Request Monitoring:** Track request IDs, timestamps, latency, retrieved chunks, token usage and estimated API costs.
- **Automated Testing:** Validate application components using Pytest.
- **Containerized Deployment:** Run the application using Docker and Docker Compose.

---

## 3. System Architecture

### Document Processing and Indexing

```text
Synthetic Campus Knowledge Documents
                |
                v
       Document Ingestion
                |
                v
        Text Preprocessing
                |
                v
          Text Chunking
                |
                v
      Sentence Transformer
       Embedding Generation
                |
                v
           ChromaDB
        Persistent Vector Store
```

### Question Answering Workflow

```text
          User Question
                |
                v
        Input Validation
                |
                v
       Question Embedding
                |
                v
        Semantic Retrieval
                |
                v
       Relevant Document Chunks
                |
                v
        Context Preparation
                |
                v
           Gemini LLM
                |
                v
       Structured Response
                |
                v
       Pydantic Validation
                |
                v
       Answer + Citations
                |
                v
        Streamlit Interface
```

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini API | Context-based answer generation |
| Sentence Transformers | Text embedding generation |
| ChromaDB | Persistent vector storage and semantic retrieval |
| LangChain Text Splitters | Document chunking |
| Pydantic | Structured response validation |
| Streamlit | Interactive application interface |
| Pytest | Automated testing |
| Pandas and NumPy | Data processing and evaluation |
| Matplotlib | Evaluation visualizations |
| Git and GitHub | Version control and repository hosting |
| Docker | Application containerization |

---

## 5. Knowledge Base and Dataset

The project uses a self-created synthetic campus knowledge base.

It contains **35 Markdown documents** organized into seven categories.

| Category | Documents |
|---|---:|
| Campus Facilities | 5 |
| Academic Procedures | 5 |
| Examination Guidelines | 5 |
| IT Support | 5 |
| Library Services | 5 |
| Student Services | 5 |
| General Campus Information | 5 |
| **Total** | **35** |

Each document contains structured metadata, including:

- Document ID
- Category
- Topic
- Version
- Description

A separate evaluation dataset contains **40 questions** used to assess retrieval relevance, answer correctness, citation accuracy, unsupported question handling and security behavior.

**Data Privacy:** All knowledge documents use synthetic campus information. No real student records, confidential institutional information or personal credentials are included.

---

## 6. Project Structure

```text
campusassist-ai/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   ├── documents/
│   │   │   ├── campus_facilities/
│   │   │   ├── academic_procedures/
│   │   │   ├── examination_guidelines/
│   │   │   ├── it_support/
│   │   │   ├── library_services/
│   │   │   ├── student_services/
│   │   │   └── general_campus_information/
│   │   │
│   │   └── evaluation/
│   │       └── evaluation_questions.json
│   │
│   └── processed/
│
├── evaluation/
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   └── evaluation_report.py
│
├── logs/
│
├── src/
│   ├── config.py
│   ├── ingest.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── llm.py
│   ├── rag_pipeline.py
│   ├── schemas.py
│   ├── security.py
│   ├── monitoring.py
│   ├── build_index.py
│   └── ask.py
│
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_rag_pipeline.py
│
├── vector_store/
│
├── docs/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

*The structure above represents the main project components.*

---

## 7. Installation and Setup

### Prerequisites

Install the following before running the application:

- Python 3.12
- Git
- A Google Gemini API key
- Docker Desktop (for containerized deployment)

### Step 1: Clone the Repository

```bash
git clone https://github.com/durgamohan06/campusassist.ai.git
```

Navigate into the project directory:

```bash
cd campusassist.ai
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment in Git Bash:

```bash
source venv/Scripts/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Configure the following variables:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_configured_gemini_model

GEMINI_INPUT_COST_PER_1M=your_input_cost
GEMINI_OUTPUT_COST_PER_1M=your_output_cost
```

Replace the example values with your actual configuration.

**Important:** Never commit your `.env` file or expose your API key in the repository.

---

## 8. Running the Application

### Step 1: Build the Knowledge Base

Run the document ingestion and indexing process:

```bash
python -m src.build_index
```

This processes the knowledge documents, generates embeddings and stores the indexed information in ChromaDB.

### Step 2: Start the Streamlit Application

```bash
python -m streamlit run app/streamlit_app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

### Step 3: Ask Questions

Enter a campus-related question in the application.

The system retrieves relevant information from the vector database, generates an answer using Gemini and displays the response with supporting source references.

---

## 9. Evaluation Framework

I implemented a separate evaluation process to assess retrieval quality and answer quality.

The evaluation dataset contains 40 questions with expected answers and expected source document IDs.

### Retrieval Evaluation

The retrieval evaluation uses:

| Metric | Purpose |
|---|---|
| Precision@5 | Measures the relevance of the top five retrieved results. |
| Recall@5 | Measures how many expected relevant documents appear in the top five results. |
| Mean Reciprocal Rank (MRR) | Measures the ranking position of the first relevant result. |

### Answer Evaluation

The answer evaluation focuses on:

- Answer correctness
- Relevance to the question
- Context grounding
- Citation accuracy
- Handling of unsupported questions

### Evaluation Acceptance Targets

| Metric | Target |
|---|---:|
| Recall@5 | ≥ 85% |
| Precision@5 | ≥ 50% |
| MRR | ≥ 0.70 |
| Answer Correctness | ≥ 85% |
| Citation Accuracy | ≥ 90% |
| Faithfulness | ≥ 90% |

These values are the predefined project acceptance targets. Actual measured results are maintained in the evaluation report.

---

## 10. Security and Guardrails

I implemented security checks to improve the reliability of the application.

The main security measures include:

- Input validation for user questions.
- Maximum question length validation.
- Prompt injection pattern detection.
- Context-based response generation.
- Handling of unsupported questions.
- Pydantic validation for structured responses.
- Error handling for invalid model responses.
- Environment variables for API credentials.

The project uses synthetic data and does not access confidential institutional or student records.

---

## 11. Monitoring and Logging

I implemented request-level monitoring to observe application performance.

The monitoring system records:

- Request ID
- Timestamp
- Query length
- Retrieval latency
- LLM latency
- Total request latency
- Number of retrieved chunks
- Available token usage
- Estimated API cost
- Request status
- Error details, when applicable

Request information is stored in JSONL format under the project's logs directory.

This helps identify errors, understand response performance and monitor API usage.

---

## 12. Automated Testing

I used Pytest to create and execute automated tests for the application.

Run the complete test suite:

```bash
pytest -v
```

Run tests with coverage:

```bash
pytest --cov=src --cov-report=term-missing
```

Run an individual test module:

```bash
pytest tests/test_chunking.py -v
```

The automated tests cover document chunking, retrieval behavior, RAG pipeline functionality and error handling.

---

## 13. GitHub Actions – Continuous Integration

I configured GitHub Actions to automate testing whenever changes are pushed to the main branch or a pull request is created.

Workflow location:

```text
.github/workflows/tests.yml
```

The workflow performs the following operations:

1. Checks out the repository.
2. Sets up Python.
3. Installs project dependencies.
4. Executes the automated test suite.
5. Generates test coverage results.

This helps maintain code quality and identify issues during future development.

---

## 14. Docker Deployment

I configured Docker to run CampusAssist AI in a containerized environment.

### Build the Docker Image

```bash
docker compose build
```

### Start the Application

```bash
docker compose up -d
```

### Check Container Status

```bash
docker compose ps
```

### View Application Logs

```bash
docker compose logs --tail=50
```

### Stop the Application

```bash
docker compose down
```

After successful deployment, access the application at:

```text
http://localhost:8501
```

Docker Compose is configured with persistent volume mappings for the vector database and monitoring logs.

---

## 15. Screenshots and Project Evidence

The following screenshots document the implementation and execution of CampusAssist AI.

| Evidence | Description |
|---|---|
| Application Home Page | Streamlit application interface. |
| Question and Answer | Generated answer for a campus-related question. |
| Source Citations | Retrieved document references supporting an answer. |
| Unsupported Question | Application response when sufficient information is unavailable. |
| Knowledge Base | Synthetic campus documents and categories. |
| Retrieval Evaluation | Retrieval evaluation results and metrics. |
| Answer Evaluation | Answer quality evaluation results. |
| Security Testing | Prompt injection and input validation results. |
| Monitoring Logs | Request latency and usage information. |
| Pytest Execution | Automated test execution results. |
| Docker Deployment | Running container and application interface. |
| GitHub Actions | Automated testing workflow execution. |

---

## 16. Future Improvements

Although the current application implements the core RAG workflow, I identified several opportunities for future development:

- Support for PDF and additional document formats.
- Hybrid retrieval combining keyword and semantic search.
- Expanded evaluation datasets.
- Authentication and role-based access control.
- Integration with additional LLM providers.
- Advanced tracing and production monitoring.
- Automated knowledge-base update workflows.

---

## 17. Learning Outcomes

Through CampusAssist AI, I gained practical experience in:

- Building an end-to-end Retrieval-Augmented Generation application.
- Preparing and processing structured knowledge documents.
- Generating embeddings using Sentence Transformers.
- Implementing semantic retrieval with ChromaDB.
- Integrating Gemini for context-based answer generation.
- Designing structured responses using Pydantic.
- Implementing prompt injection protection and security guardrails.
- Evaluating retrieval and answer quality separately.
- Writing automated tests using Pytest.
- Monitoring application latency and API usage.
- Deploying Python applications using Docker.
- Managing source code and project versions using Git and GitHub.

---

## 18. Project Links

**GitHub Repository:**  
https://github.com/durgamohan06/campusassist.ai

**Project Documentation:**  
The repository contains the complete source code, project structure, implementation details, evaluation resources, configuration files and supporting documentation.

---

## 19. Author

**Durga Mohan Pendem**

AI/ML | Generative AI | Python | RAG | Data Engineering

GitHub: [durgamohan06](https://github.com/durgamohan06)

---

*CampusAssist AI – An evaluated Retrieval-Augmented Generation application for campus information assistance.*