import zipfile
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from io import BytesIO
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from uuid import uuid4
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

app = FastAPI(
    title="Ephemeral AI Knowledge Assistant",
    description="Temporary document-based question answering API",
    version="1.0.0"
)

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

Answer the question using ONLY the provided context.

If the context does not contain enough information,
clearly say that the document does not provide enough information.

Context:
{context}

Question:
{question}
""")

parser = StrOutputParser()

rag_chain = prompt | llm | parser

sessions = {}

class ChatRequest(BaseModel):
    session_id: str
    question: str
    top_k: int = 3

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
                    "page": page["page"]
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

@app.post("/chat")
def chat(request: ChatRequest):

    results = retrieve_chunks(
        request.session_id,
        request.question,
        request.top_k
    )

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    answer = rag_chain.invoke({
        "context": context,
        "question": request.question
    })

    sources = [
        doc.metadata for doc in results
    ]

    return {
        "answer": answer,
        "sources": sources
    }

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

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

    chunks = chunk_document(
        pages,
        file.filename or "uploaded_document"
    )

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

    print("Vectors stored in FAISS:", vector_store.index.ntotal)

    print("Total embeddings:", len(vectors))
    print("Vector dimensions:", len(vectors[0]))

    if not total_text:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the document"
        )
    
    return {
        "filename": file.filename,
        "sections_extracted": len(pages),
        "total_characters": len(total_text),
        "total_chunks": len(chunks),
        "first_chunk_preview": chunks[0]["text"][:500] if chunks else "",
        "first_chunk_metadata": chunks[0]["metadata"] if chunks else {},
        "session_id": session_id,
    }
