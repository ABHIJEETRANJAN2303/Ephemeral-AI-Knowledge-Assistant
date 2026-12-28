# Context — Ephemeral AI Knowledge Assistant

> Your documents. Your questions. Clear answers.

Context is a temporary document-chat application that allows users to upload PDF, DOCX, and TXT files and ask questions grounded in their contents. It combines dense semantic retrieval and sparse keyword retrieval to find relevant passages and generate accurate, context-aware answers using an LLM.

![Context Homepage](<img width="2047" height="1331" alt="image" src="https://github.com/user-attachments/assets/30ba850b-ec3c-4a33-a77a-8fad8079c46a" />
)

## Features

- **Multi-format Document Ingestion:** Upload PDF, DOCX, and TXT files with a maximum file size of 10 MB.
- **Text Extraction & Semantic Chunking:** Extract document content and split it into overlapping chunks while preserving source and page metadata where available.
- **Dense Retrieval:** Generate 384-dimensional embeddings using Sentence Transformers (`all-MiniLM-L6-v2`) and retrieve relevant chunks using FAISS.
- **Sparse Retrieval:** Implement BM25 keyword-based search for precise term matching.
- **Hybrid Retrieval:** Combine dense and sparse retrieval rankings using Reciprocal Rank Fusion (RRF), followed by duplicate removal.
- **Context-Grounded Answers:** Generate answers using the Groq API based on retrieved document context, with source citations.
- **Conversational Follow-ups:** Maintain recent conversation context and rewrite follow-up questions into standalone retrieval queries.
- **Evidence-Based Abstention:** Handle unsupported questions by explicitly indicating when the document lacks sufficient information.
- **Temporary Sessions:** Manage document indexes and conversation history in memory, with explicit session clearing and inactivity-based cleanup.

## Architecture

```text
                   User
                    |
              Web Interface
             (HTML/CSS/JS)
                    |
                 FastAPI
                    |
             Document Upload
                    |
          PDF / DOCX / TXT Parsing
                    |
          Text Extraction & Chunking
                    |
          Sentence Transformer Model
                    |
              Embeddings
                    |
             +------+------+
             |             |
            FAISS         BM25
         Dense Search  Sparse Search
             |             |
             +------+------+
                    |
          Reciprocal Rank Fusion
                   (RRF)
                    |
             Deduplication
                    |
           Retrieved Context
                    |
                Groq LLM
                    |
          Grounded Answer
            + Citations
                    |
                  User
```

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python 3.12, FastAPI |
| LLM Integration | Groq API |
| LLM Model | `openai/gpt-oss-120b` |
| Embeddings | Sentence Transformers |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Document Parsing | PyPDF, python-docx |
| Text Chunking | LangChain Text Splitters |
| Data Validation | Pydantic |

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Groq API key

### 1. Clone the Repository

```bash
git clone https://github.com/ABHIJEETRANJAN2303/Ephemeral-AI-Knowledge-Assistant.git

cd Ephemeral-AI-Knowledge-Assistant
```

### 2. Create a Virtual Environment

**macOS / Linux**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

**Windows**

```powershell
py -3.12 -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Obtain an API key from [Groq Console](https://console.groq.com/).

**Never commit your `.env` file or expose API keys in the frontend.**

### 5. Run the Application

```bash
uvicorn app.main:app --reload
```

Open the application:

**http://127.0.0.1:8000**

API documentation:

**http://127.0.0.1:8000/docs**

The embedding model is downloaded when it is first initialized. Initial startup may take longer.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serve the web application |
| GET | `/health` | Backend health check |
| POST | `/upload` | Upload and process a document |
| POST | `/chat` | Ask questions about an uploaded document |
| DELETE | `/session/{session_id}` | Clear a document session |

## Retrieval Evaluation

A manually labelled evaluation was conducted using fifteen queries against a sample document corpus.

### Retrieval Performance

| Retrieval Method | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|
| Dense Retrieval (FAISS) | 0.467 | 0.367 | **0.750** |
| Sparse Retrieval (BM25) | 0.400 | 0.300 | 0.435 |
| Hybrid Retrieval (RRF) | **0.600** | **0.467** | 0.700 |

**Observations:**
- Hybrid retrieval achieved the highest Precision@3 and Recall@3 in this evaluation.
- Dense retrieval achieved the highest MRR.
- Combining semantic and keyword retrieval improved the overall retrieval results for this small test set.

These results are preliminary and based on fifteen manually labelled queries and one sample corpus. They should not be interpreted as general performance guarantees.

### Retrieval Latency Benchmark

A five-run local benchmark was conducted using the query:

`When and where was Virat Kohli born?`

| Retrieval Stage | Mean Latency |
|---|---:|
| Dense Retrieval | 255.659 ms |
| BM25 Retrieval | 1.729 ms |
| RRF | 0.030 ms |
| Total Retrieval Latency | 257.419 ms |

These measurements represent local retrieval-stage latency only. They exclude document ingestion, embedding generation, LLM inference, and network overhead. They are not end-to-end production latency measurements.

### LLM Token Usage & Latency

The application captures token usage and inference latency from LLM response metadata.

Example local observations:

| Operation | Input Tokens | Output Tokens | Latency |
|---|---:|---:|---:|
| Initial Answer | 719 | 79 | 0.73 s |
| Follow-up Rewriting | 151 | 145 | 0.45 s |
| Follow-up Answer | 785 | 97 | 0.52 s |

These are individual test observations, not averages or service-level guarantees.

## Temporary Session Management & Privacy

- Document indexes and conversation history are maintained in application memory.
- No persistent database or permanent document storage is used.
- Users can explicitly clear their sessions using the **New Session** button.
- Inactive sessions are eligible for cleanup after 30 minutes when a subsequent upload or chat request triggers the cleanup check.
- The frontend sends a best-effort cleanup request when the browser page is closed or navigated away from.
- Document context and user questions are sent to the configured Groq API for answer generation.

**Privacy note:** Temporary in-memory sessions do not guarantee forensic deletion or control third-party provider retention. Avoid uploading confidential documents unless you are comfortable with the applicable provider data-handling terms.

## Design Decisions & Trade-offs

- Used in-memory session storage to avoid persistent document and conversation storage.
- Combined FAISS and BM25 to support both semantic similarity and keyword matching.
- Used RRF to combine rankings without requiring score normalization.
- Excluded cross-encoder reranking to keep the deployment resource footprint manageable.
- Prioritized evidence-grounded answers and abstention over unsupported generation.
- Used a lightweight FastAPI backend serving a vanilla JavaScript frontend.

## Project Demo

**GitHub Repository:**  
[Ephemeral AI Knowledge Assistant](https://github.com/ABHIJEETRANJAN2303/Ephemeral-AI-Knowledge-Assistant)

**Video Demonstration:**  
https://drive.google.com/file/d/108vaZhiFNiH08vtoOV0QUq0tx99e93yc/view?usp=sharing

## Project Status

The application is runnable locally. A public production deployment is not currently available.

---

**Built with Python, FastAPI, LangChain, FAISS, BM25, Sentence Transformers, and Groq.**
