import zipfile
import re
import time

from io import BytesIO
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

from pypdf import PdfReader
from docx import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from rank_bm25 import BM25Okapi

from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

load_dotenv()

app = FastAPI(
    title="Ephemeral AI Knowledge Assistant",
    description="Temporary document-based question answering API",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

@app.get("/")
def serve_dashboard():
    return FileResponse(BASE_DIR / "static" / "index.html")

MAX_FILE_SIZE = 10 * 1024 * 1024

embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are a document question-answering assistant.

Rules:
1. Answer using only the information in the provided context.
2. Do not use outside knowledge or make unsupported assumptions.
3. If the context does not contain enough evidence, clearly state:
   "The document does not provide enough information to answer this question."
4. Ignore context passages that are unrelated to the question.
5. Be concise and factual.

Context:
{context}

Question:
{question}

Answer:
""")

rag_chain = prompt | llm

contextualize_prompt = ChatPromptTemplate.from_template("""
Given the conversation history and the latest user question,
rewrite the question as a standalone question.

Do not answer the question.
Preserve the original meaning.

Conversation history:
{chat_history}

Latest question:
{question}

Standalone question:
""")

question_rewriter = contextualize_prompt | llm

bm25_sessions = {}

sessions = {}

def delete_session_data(session_id: str):
    sessions.pop(session_id, None)
    bm25_sessions.pop(session_id, None)
    chat_histories.pop(session_id, None)
    session_last_active.pop(session_id, None)


def cleanup_expired_sessions():
    current_time = time.time()

    expired_sessions = [
        session_id
        for session_id, last_active in session_last_active.items()
        if current_time - last_active > SESSION_TIMEOUT_SECONDS
    ]

    for session_id in expired_sessions:
        delete_session_data(session_id)

chat_histories = {}

SESSION_TIMEOUT_SECONDS = 30 * 60
session_last_active = {}

class ChatRequest(BaseModel):
    session_id: str
    question: str
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be empty")
        return value

@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    delete_session_data(session_id)

    return {"status": "cleared"}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Backend is running"
    }

def extract_pdf(content: bytes):
    pdf = PdfReader(BytesIO(content))

    pages = []

    for page_number, page in enumerate(pdf.pages, start=1):
        text = page.extract_text() or ""

        pages.append({
            "page": page_number,
            "text": text
        })
    return pages

def extract_docx(content: bytes):
    document = Document(BytesIO(content))

    sections = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            sections.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip()
                for cell in row.cells
            )

            if row_text.strip():
                sections.append(row_text)

    text = "\n".join(sections)

    return [{
        "page": None,
        "text": text
    }]

def extract_txt(content: bytes):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="TXT file must use UTF-8 encoding"
        )
    return [{
        "page": None,
        "text": text
    }]

def validate_file_content(content: bytes, extension: str):

    if extension == ".pdf":
        if b"%PDF-" not in content[:1024]:
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file"
            )

    elif extension == ".docx":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                files = archive.namelist()

                if (
                    "[Content_Types].xml" not in files
                    or "word/document.xml" not in files
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid DOCX file"
                    )

        except zipfile.BadZipFile:
            raise HTTPException(
                status_code=400,
                detail="Invalid DOCX file"
            )

    elif extension == ".txt":
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="TXT file must use UTF-8 encoding"
            )

def extract_document(content: bytes, extension: str):
    try:
        if extension == ".pdf":
            return extract_pdf(content)

        elif extension == ".docx":
            return extract_docx(content)

        elif extension == ".txt":
            return extract_txt(content)

        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type"
            )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to process document. File may be corrupted."
        )

def chunk_document(pages, filename: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for page in pages:
        split_texts = splitter.split_text(page["text"])

        for chunk in split_texts:
            chunks.append({
                "text": chunk,
                "metadata": {
                    "source": filename,
                    "page": page["page"],
                    "chunk_id": len(chunks)
                }
            })

    return chunks

def retrieve_chunks(session_id: str, question: str, k: int = 3):
    vector_store = sessions.get(session_id)

    if vector_store is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found or expired"
        )

    results = vector_store.similarity_search(
        question,
        k=k
    )

    return results

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "when", "where", "what", "who", "why", "how",
    "and", "or", "but", "in", "on", "at", "to",
    "of", "for", "with", "by", "from"
}


def tokenize(text: str):
    words = re.findall(r"\b[a-z0-9]+\b", text.lower())

    return [
        word for word in words
        if word not in STOP_WORDS
    ]

def retrieve_bm25(session_id: str, question: str, k: int = 3):
    session = bm25_sessions.get(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found or expired"
        )

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    scores = session["index"].get_scores(query_tokens)

    if max(scores) <= 0:
        return []

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    results = [
        Document(
            page_content=session["chunks"][i]["text"],
            metadata=session["chunks"][i]["metadata"]
        )
        for i in top_indices
    ]

    return results

def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=3,
    rrf_constant=60
):
    fused_scores = {}
    chunk_lookup = {}

    for results in [dense_results, sparse_results]:
        for rank, doc in enumerate(results, start=1):
            chunk_id = doc.metadata["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (rrf_constant + rank)
            )

            chunk_lookup[chunk_id] = doc

    ranked_chunk_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    return [
        chunk_lookup[chunk_id]
        for chunk_id in ranked_chunk_ids[:k]
    ]

def deduplicate_chunks(results):
    seen_texts = set()
    unique_results = []

    for doc in results:
        normalized_text = doc.page_content.strip()

        if normalized_text not in seen_texts:
            seen_texts.add(normalized_text)
            unique_results.append(doc)

    return unique_results

def deduplicate_sources(results):
    seen_sources = set()
    unique_sources = []

    for doc in results:
        source_key = (
            doc.metadata.get("source"),
            doc.metadata.get("page")
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)
            unique_sources.append({
                "source": source_key[0],
                "page": source_key[1]
            })

    return unique_sources

@app.post("/chat")
def chat(request: ChatRequest):

    cleanup_expired_sessions()

    if request.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found or expired"
        )

    session_last_active[request.session_id] = time.time()

    chat_history = chat_histories.get(request.session_id, [])

    standalone_question = request.question

    if chat_history:
        rewrite_start = time.perf_counter()

        try:
            rewrite_response = question_rewriter.invoke({
                "chat_history": "\n".join(
                    f"{message['role']}: {message['content']}"
                    for message in chat_history[-6:]
                ),
                "question": request.question
            })
        except Exception:
            raise HTTPException(
                status_code=502,
                detail="AI service is temporarily unavailable. Please try again."
            )

        rewrite_latency = time.perf_counter() - rewrite_start

        standalone_question = rewrite_response.content

        rewrite_usage = rewrite_response.usage_metadata or {}

        print(f"Rewrite latency: {rewrite_latency:.2f} seconds")
        print(f"Rewrite input tokens: {rewrite_usage.get('input_tokens', 0)}")
        print(f"Rewrite output tokens: {rewrite_usage.get('output_tokens', 0)}")

    dense_results = retrieve_chunks(
        request.session_id,
        standalone_question,
        k=10
    )

    sparse_results = retrieve_bm25(
        request.session_id,
        standalone_question,
        k=10
    )

    results = reciprocal_rank_fusion(
        dense_results,
        sparse_results,
        k=10
    )

    results = deduplicate_chunks(results)[:request.top_k]

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No relevant chunks found for this question"
        )

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    start_time = time.perf_counter()

    try:
        response = rag_chain.invoke({
            "context": context,
            "question": request.question
        })
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="AI service is temporarily unavailable. Please try again."
        )

    llm_latency = time.perf_counter() - start_time

    answer = response.content
    token_usage = response.usage_metadata or {}
    input_tokens = token_usage.get("input_tokens", 0)
    output_tokens = token_usage.get("output_tokens", 0)
    total_tokens = token_usage.get("total_tokens", 0)

    print(f"LLM latency: {llm_latency:.2f} seconds")
    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print(f"Total tokens: {total_tokens}")

    if "does not provide enough information" in answer.lower():
        sources = []
    else:
        sources = deduplicate_sources(results)

    chat_history.append({
        "role": "user",
        "content": request.question
    })

    chat_history.append({
        "role": "assistant",
        "content": answer
    })

    chat_histories[request.session_id] = chat_history[-6:]

    return {
        "answer": answer,
        "sources": sources
    }

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    cleanup_expired_sessions()

    allowed_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain"
    }

    filename = (file.filename or "").lower()
    extension = "." + filename.rsplit(".",1)[-1] if "." in filename else ""

    if extension not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type"
        )

    actual_content_type = (file.content_type or "").split(";")[0].strip()

    if actual_content_type != allowed_types[extension]:
        raise HTTPException(
            status_code=400,
            detail="Invalid file content type"
        )
    
    content = await file.read(MAX_FILE_SIZE+1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit"
        )

    validate_file_content(content, extension)

    pages = extract_document(content, extension)

    total_text = "\n".join(
        page["text"] for page in pages
    ).strip()

    if not total_text:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the document"
        )

    chunks = chunk_document(
        pages,
        file.filename or "uploaded_document"
    )

    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25_index = BM25Okapi(tokenized_chunks)

    vectors = embedding_model.embed_documents(
        [chunk["text"] for chunk in chunks]
    )

    text_embeddings = [
        (chunk["text"],vector)
        for chunk,vector in zip(chunks,vectors)
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    vector_store = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embedding_model,
        metadatas=metadatas
    )

    session_id = str(uuid4())
    sessions[session_id] = vector_store

    session_last_active[session_id] = time.time()

    bm25_sessions[session_id] = {
        "index": bm25_index,
        "chunks": chunks
    }
    
    return {
        "filename": file.filename,
        "sections_extracted": len(pages),
        "total_characters": len(total_text),
        "total_chunks": len(chunks),
        "first_chunk_preview": chunks[0]["text"][:500] if chunks else "",
        "first_chunk_metadata": chunks[0]["metadata"] if chunks else {},
        "session_id": session_id,
    }
