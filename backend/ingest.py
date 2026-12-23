import os
import fitz  # PyMuPDF
import chromadb
from google import genai
from dotenv import load_dotenv

# 1. Load secrets from .env and connect to Gemini
load_dotenv()
client = genai.Client()  # Automatically picks up GEMINI_API_KEY

# 2. Initialize a local ChromaDB vector database inside ./chroma_db
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="policy_docs")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Splits a page of text into overlapping pieces."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 20]  # skip tiny empty fragments


def embed_text(text: str) -> list[float]:
    """Converts a text chunk into a numerical vector using Gemini."""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values


def ingest_pdf(file_path: str) -> int:
    """Reads a PDF page-by-page, chunks it, embeds it, and saves to ChromaDB."""
    doc_name = os.path.basename(file_path)
    pdf = fitz.open(file_path)
    total_chunks = 0

    for page_index in range(len(pdf)):
        page_num = page_index + 1  # Human-readable page number (starts at 1)
        page_text = pdf[page_index].get_text()

        if not page_text.strip():
            continue  # Skip blank or image-only pages

        chunks = chunk_text(page_text)

        for chunk_idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_name}_p{page_num}_c{chunk_idx}"
            vector = embed_text(chunk)

            collection.upsert(
                ids=[chunk_id],
                embeddings=[vector],
                documents=[chunk],
                metadatas=[{
                    "doc_name": doc_name,
                    "page": page_num,
                }],
            )
            total_chunks += 1

    pdf.close()
    return total_chunks


if __name__ == "__main__":
    # Quick local test: drop any PDF inside the data/ folder and update the filename
    sample_pdf = "data/sample.pdf"
    if os.path.exists(sample_pdf):
        count = ingest_pdf(sample_pdf)
        print(f"Done! Stored {count} chunks from {sample_pdf} in ChromaDB.")
    else:
        print(f"Put a PDF at '{sample_pdf}' to test ingestion.")