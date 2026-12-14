LLM-Service

"Python" (https://img.shields.io/badge/Python-3.12-3776AB)
"FastAPI" (https://img.shields.io/badge/FastAPI-Backend-009688)
"Docker" (https://img.shields.io/badge/Docker-Containerized-2496ED)
"RAG" (https://img.shields.io/badge/RAG-Document_QA-8A2BE2)
"Gemini" (https://img.shields.io/badge/Gemini-API-4285F4)
"Groq" (https://img.shields.io/badge/Groq-API-F55036)
"NVIDIA" (https://img.shields.io/badge/NVIDIA-API-76B900)

C3 iTech Technology | AI Engineering Internship
Milestones: M1 — Multi-provider LLM Service | M2 — Document Question Answering
Developed by: Likitha T

---

1. Project Overview

LLM-Service is a FastAPI-based backend that integrates multiple large language model providers through a unified API.

The project was developed incrementally across two milestones.

- M1 — Multi-provider LLM Service: Implements real-time streaming, structured data extraction, automatic provider fallback, response caching and reliability safeguards.
- M2 — Document Question Answering: Extends the existing service with PDF ingestion, hybrid retrieval, reranking, relevance gating and citation-grounded answer generation.

The system uses Retrieval-Augmented Generation (RAG) to retrieve relevant document passages before generating answers. When sufficient evidence is unavailable, it abstains instead of generating unsupported information.

2. Key Features

M1 — Multi-provider LLM Service

- Real-time streaming: Incremental LLM responses using Server-Sent Events (SSE).
- Structured extraction: Converts unstructured payment-related text into validated JSON.
- Automatic provider fallback: Gemini → Groq → NVIDIA.
- Response caching: Bounded in-memory TTL cache for repeated chat requests.
- Reliability safeguards: Provider timeouts, concurrency limits, request-rate limiting and controlled error handling.
- Containerization: Dockerized application with a non-root runtime user.

M2 — Document Question Answering

- Page-aware PDF parsing: Extracts normal text, structured tables and scanned pages.
- OCR processing: Extracts text from scanned PDF pages using Tesseract.
- Document chunking: Creates overlapping chunks while preserving document, section and page metadata.
- Embeddings: Generates document and query embeddings using NVIDIA Nemotron.
- Hybrid retrieval: Combines BM25 keyword retrieval and vector similarity.
- Reciprocal Rank Fusion: Combines ranked results from both retrieval methods.
- Reranking: Reorders the top retrieved candidates using a dedicated reranker.
- Question rewriting: Uses conversation history to resolve follow-up questions.
- Relevance gating: Rejects unsupported questions before answer generation.
- Grounded responses: Generates answers using retrieved document evidence.
- Citation validation: Reconstructs citations from retrieved chunks and validates quoted evidence.
- Evaluation: Uses a 30-question golden dataset to compare baseline and improved retrieval pipelines.

3. System Architecture

Overall architecture

                         Client
                           |
                        FastAPI
                           |
          +----------------+----------------+
          |                |                |
       /health           /chat           /extract
                           |
                       TTL Cache
                           |
                    Fallback Router
                           |
                Gemini → Groq → NVIDIA
                           |
                    SSE / JSON Response


                  M2 — Document QA
                           |
                        /answer
                           |
                  Conversation History
                           |
                  Question Rewriting
                           |
                  Hybrid Retrieval
                    /           \
                 BM25        Vector Search
                    \           /
                 Reciprocal Rank Fusion
                           |
                      Top 20
                           |
                       Reranking
                           |
                       Top 5
                           |
                   Relevance Gate
                     /        \
                 Accepted    Rejected
                    |           |
             Answer Generation  Abstention
                    |
             Citation Validation
                    |
                JSON Response

M2 processing pipeline

Stage| Operation| Execution
1| PDF parsing| Local
2| Chunking and metadata generation| Local
3| Embedding generation and index storage| Local
4| Hybrid retrieval using BM25 and vectors| API runtime
5| Reciprocal Rank Fusion| API runtime
6| Reranking top 20 candidates to top 5| API runtime
7| Relevance gating| API runtime
8| Grounded answer generation and citation validation| API runtime

Parsing and embedding generation are performed before runtime. The application loads the precomputed document chunks and embedding vectors when it starts.

4. Technology Stack

Component| Technology
Programming language| Python
Backend framework| FastAPI
ASGI server| Uvicorn
LLM integration| OpenAI-compatible asynchronous SDK
Data validation| Pydantic
Streaming protocol| Server-Sent Events
Response caching| cachetools TTLCache
PDF text extraction| PyMuPDF
Table extraction| pdfplumber
OCR| Tesseract, pytesseract
Image processing| Pillow
Embedding storage| NumPy
Keyword retrieval| rank-bm25
Embedding model| NVIDIA Nemotron 3.5 Embed 1B
Reranking model| NVIDIA Nemotron 3.5 Rerank 1B
Testing| pytest, pytest-asyncio
Containerization| Docker
CI| GitHub Actions
Version control| Git and GitHub

5. Supported LLM Providers

The existing M1 provider router is reused for chat, extraction and M2 answer generation.

Priority| Provider| Model
1| Gemini| "gemini-3.5-flash-lite"
2| Groq| "openai/gpt-oss-20b"
3| NVIDIA| "nvidia/nemotron-3.5-super-vl-120b-a12b"

The configured fallback order is Gemini → Groq → NVIDIA.

M2 retrieval models

Purpose| Model
Document and query embeddings| "nvidia/nemotron-3.5-embed-1b"
Embedding dimensions| 2048
Embedding batch size| 16
Reranking| "nvidia/nemotron-3.5-rerank-1b"

6. PDF Ingestion and Parsing

The ingestion pipeline processes PDF documents page by page and preserves page-level metadata.

Parser implementation

Page type| Tool| Processing| Output
Text| PyMuPDF| Extracts embedded PDF text| Page text with metadata
Table| pdfplumber| Extracts tables and formats them as Markdown| Structured table blocks
Scanned| PyMuPDF + Tesseract| Renders the page and performs OCR| Extracted text with page metadata

Parsing configuration

Parameter| Configuration
Scanned-page word threshold| 20 words
OCR rendering resolution| 250 DPI
OCR language| English
Table representation| Markdown
Page metadata| Page number, page type, title and word count

Pages containing fewer than 20 extracted words and no detected tables are classified as scanned pages and processed using OCR.

Quality validation

The parser validates extracted page titles.

A page is flagged with "needs_person_review" when:

- Its title is empty.
- Its title contains only digits.
- Its title contains fewer than three alphabetic characters.

This helps identify potentially unreliable extraction results instead of silently accepting them.

7. Document Chunking and Embedding

Extracted document content is converted into overlapping chunks for retrieval.

Chunking configuration

Parameter| Value
Chunk size| 120 words
Chunk overlap| 30 words
Table handling| Preserved as a logical unit
Metadata| Document, section, page and page type

Each chunk retains its source information so that retrieved evidence can be traced back to the original PDF.

Embedding generation

The NVIDIA Nemotron 3.5 Embed 1B model generates embeddings for the document chunks.

- Embedding dimension: 2048.
- Batch size: 16.
- Vector storage: NumPy ".npy" format.

The generated index contains:

data/
├── chunks.json
├── vectors.npy
└── index_metadata.json

"chunks.json" stores the document chunks and metadata. "vectors.npy" stores the corresponding embedding matrix. "index_metadata.json" records the embedding model, dimensions and chunk count.

The embedding model must remain consistent between document indexing and query embedding.

8. Retrieval and Answer Generation

M2 uses a multi-stage retrieval pipeline to identify relevant document evidence.

8.1 Question rewriting

When conversation history is provided, the question rewriter converts follow-up questions into standalone questions.

For example:

- Previous context: "What is the main subject of this document?"
- Follow-up: "Can you explain that in more detail?"

The rewritten question is used for retrieval.

8.2 Hybrid retrieval

Two retrieval methods are combined:

- BM25: Lexical retrieval based on keyword relevance.
- Vector search: Semantic retrieval using embedding similarity.

The ranked results are combined using Reciprocal Rank Fusion (RRF).

8.3 Reranking

The combined retrieval results are passed to the NVIDIA Nemotron 3.5 Rerank 1B model.

- Initial candidates: Top 20.
- Final candidates: Top 5.

The reranker scores and reorders candidate passages according to their relevance to the query.

8.4 Multi-signal relevance gate

The improved pipeline uses the "multisignal_or" relevance gate.

Signal| Threshold
BM25 score| 2.07566
Reranker score| -3.57613

A query is accepted when either condition is satisfied:

BM25 score >= 2.07566
OR
Reranker score >= -3.57613

If neither condition is satisfied, the system abstains without calling the answer-generation model.

8.5 Grounded answer generation

When relevant evidence is accepted:

1. The top five retrieved chunks are supplied as context.
2. The existing M1 provider fallback router generates the answer.
3. The model is instructed to answer using the retrieved evidence.
4. Citations are reconstructed from the actual retrieved chunks.
5. Unsupported or invalid citations are rejected.

If no valid citation remains, the system abstains rather than returning an unsupported answer.

The standard abstention response is:

I don't know. I could not find this in the document.

9. API Endpoints

Method| Endpoint| Description
GET| "/health"| Check application availability
POST| "/chat"| Stream an LLM-generated answer
POST| "/extract"| Extract structured payment information
POST| "/answer"| Answer questions using the indexed document

Interactive API documentation is available through FastAPI Swagger UI at "/docs".

9.1 Document Question Answering — "/answer"

Request:

{
  "question": "What is the main subject of this document?",
  "history": []
}

Request with conversation history:

{
  "question": "What about its credits?",
  "history": [
    {
      "role": "user",
      "content": "What is 24BSMA201 about?"
    },
    {
      "role": "assistant",
      "content": "It is a mathematics course."
    }
  ]
}

Response structure:

{
  "answer": "The document describes its main subject. [p.2]",
  "found": true,
  "citations": [
    {
      "source": "source.pdf",
      "page": 2,
      "quote": "Exact supporting text from the retrieved chunk."
    }
  ]
}

The response quotation above is illustrative; actual citations are generated from retrieved document content.

Abstention response:

{
  "answer": "I don't know. I could not find this in the document.",
  "found": false,
  "citations": []
}

9.2 Health Check

Invoke-RestMethod http://127.0.0.1:8000/health

The health response retains the existing M1 health schema.

9.3 Streaming Chat

Request:

{
  "message": "Explain artificial intelligence in two sentences."
}

The "/chat" endpoint returns a "text/event-stream" response.

SSE Event| Description
"meta"| Provider, model and cache status
"token"| Incremental answer text
"done"| Successful completion and latency metrics
"error"| Controlled streaming failure

9.4 Structured Extraction

Request:

{
  "text": "Rahul paid 500 rupees on 3 Dec."
}

The endpoint extracts payment-related fields and validates the generated JSON using Pydantic.

10. Evaluation Strategy

M2 uses a 30-question golden dataset to compare the baseline retrieval pipeline with the improved pipeline.

Golden dataset composition

Question type| Count| Purpose
Text| 12| Normal text retrieval
Table| 6| Structured table retrieval
Scan| 6| OCR-based retrieval
Unanswerable| 6| Abstention behaviour
Total| 30| 

Baseline vs Improved

Metric| Baseline| Improved
Right page in top 5| 24/24| 24/24
Right page cited| 24/24| 24/24
Answer correct| 100.0%| 100.0%
Correct "I don't know"| 6/6| 6/6
Wrong "I don't know"| 0/24| 0/24
Median latency| 1.27 s| 1.85 s
p95 latency| 1.82 s| 2.13 s
Estimated input tokens| 25,397| 55,280
Estimated output tokens| 638| 641
Estimated cost| Not configured| Not configured

Evaluation methodology

Baseline:

- Vector search only.
- No question rewriting.
- No relevance gating.

Improved:

- Question rewriting.
- Hybrid retrieval using BM25 and vector similarity.
- Reciprocal Rank Fusion.
- Reranking.
- Multi-signal relevance gating.

Evaluation details

- Numeric answers use numeric matching with a tolerance of "1e-9".
- Descriptive answers use normalized phrase matching.
- Token-level F1 is used as a secondary fallback with a threshold of "0.50".
- Citation correctness uses validated citation metadata.
- The evaluation is deterministic and does not use an LLM judge.
- Token counts are estimated using characters divided by four, not provider-reported usage.
- Cost is not configured in the current report.

CI score

The evaluation score is calculated as:

CI Score =
(Correct answers on answerable questions
 + Correct abstentions on unanswerable questions)
 / Total questions

Pipeline| CI Score
Baseline| 1.000
Improved| 1.000

11. Continuous Integration

GitHub Actions is used to run automated tests and a reduced golden-set evaluation.

The evaluation workflow:

1. Checks out the repository.
2. Sets up Python 3.12.
3. Installs project dependencies.
4. Runs the automated test suite.
5. Evaluates a balanced 10-question subset.
6. Fails the workflow if the evaluation score falls below the configured threshold.

Evaluation command

python eval.py --n 10 --min-score 0.70

Full evaluation command

python eval.py --n 30 --min-score 0.70

The full evaluation generates:

- "report.md" — evaluation summary and metric comparison.
- "question_results.csv" — per-question evaluation results.

The CI workflow uses GitHub Actions secrets for provider API credentials. API keys are not stored in the workflow file.

12. Local Setup and Installation

Prerequisites

- Python 3.12
- Git
- Gemini, Groq and NVIDIA API credentials
- Tesseract OCR installed and accessible through PATH
- Docker Desktop (optional)

Clone the repository

git clone https://github.com/likitha-thatikondla/llm-service.git
cd llm-service

Create a virtual environment

python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1

Install dependencies

python -m pip install -r requirements.txt

The PDF ingestion tools can be installed separately for local parsing:

python -m pip install pdfplumber pymupdf pytesseract Pillow

Configure environment variables

Create a local ".env" file using the provided template:

Copy-Item .env.example .env

Configure the required provider credentials and model names:

GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

NVIDIA_API_KEY=your_nvidia_api_key
NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b

Optional M2 configuration

EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
EMBEDDING_DIMENSIONS=2048

RERANK_MODEL=nvidia/nemotron-3.5-rerank-1b

RELEVANCE_GATE_MODE=multisignal_or
BM25_THRESHOLD=2.07566
RERANKER_THRESHOLD=-3.57613

Never commit ".env" or expose API credentials in source control.

Start the application

python -m uvicorn main:app --host 127.0.0.1 --port 8000

- API base URL: "http://127.0.0.1:8000"
- Swagger UI: "http://127.0.0.1:8000/docs"
- ReDoc: "http://127.0.0.1:8000/redoc"

13. Testing and Validation

Run automated tests

python -m pytest -q tests

Run the full document QA evaluation

python eval.py --n 30 --min-score 0.70

Run the reduced CI evaluation

python eval.py --n 10 --min-score 0.70

The evaluation script produces the report and per-question CSV output.

14. Docker Execution

Ensure Docker Desktop is running in Linux container mode.

Build the image

docker build -t llm-service:latest .

Run the container

docker run -d --name llm-service-container --env-file .env -p 127.0.0.1:8001:8000 llm-service:latest

Verify the container

docker ps --filter "name=llm-service-container"
docker logs llm-service-container

Check container health

Invoke-RestMethod http://127.0.0.1:8001/health

Swagger UI:

http://127.0.0.1:8001/docs

Stop the container

docker stop llm-service-container

15. Project Repository

GitHub: https://github.com/likitha-thatikondla/llm-service

Author

Likitha T
B.E. Computer Science and Engineering (AI & ML)
Sri Sairam Engineering College

Developed as part of the C3 iTech Technology AI Engineering Internship. 
