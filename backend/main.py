import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.ingest import ingest_pdf
from backend.retriever import retrieve_chunks
from backend.llm import generate_answer, AnswerResponse

app = FastAPI(title="Policy RAG with Citations")

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Policy RAG API is running"}


@app.post("/ingest")
async def upload_and_ingest(file: UploadFile = File(...)):
    """Uploads a PDF to data/ and ingests its chunks into ChromaDB."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_path = os.path.join(DATA_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    ingest_pdf(file_path)
    return {"status": "success", "file": file.filename, "path": file_path}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: AskRequest):
    """Retrieves relevant chunks and returns a Gemini answer with citations."""
    chunks = retrieve_chunks(payload.question, top_k=payload.top_k)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No chunks found in ChromaDB. Upload and ingest a PDF first.",
        )

    return generate_answer(payload.question, chunks)