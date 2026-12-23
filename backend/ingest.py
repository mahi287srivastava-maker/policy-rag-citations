import os
import pymupdf
import chromadb
from google import genai
from dotenv import load_dotenv

# Load GEMINI_API_KEY from .env
load_dotenv()

# Initialize Gemini client and local ChromaDB
client = genai.Client()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="policy_docs")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Splits text into overlapping chunks for better retrieval."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_pdf(file_path: str) -> None:
    """Extracts text from a PDF page by page, embeds chunks, and stores them in ChromaDB."""
    if not os.path.exists(file_path):
        print(f"File not found: '{file_path}'. Put a PDF at '{file_path}' to test ingestion.")
        return

    pdf = pymupdf.open(file_path)
    filename = os.path.basename(file_path)

    documents = []
    metadatas = []
    ids = []
    embeddings = []

    chunk_counter = 0
    for page_num, page in enumerate(pdf, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue

        page_chunks = chunk_text(text)
        for chunk in page_chunks:
            response = client.models.embed_content(
                model="text-embedding-004",
                contents=chunk,
            )
            embeddings.append(response.embeddings[0].values)
            documents.append(chunk)
            metadatas.append({"source": filename, "page": page_num})
            ids.append(f"{filename}_p{page_num}_c{chunk_counter}")
            chunk_counter += 1

    pdf.close()

    if not documents:
        print(f"No readable text found in '{file_path}'.")
        return

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    print(f"Done! Stored {len(documents)} chunks from '{file_path}' in ChromaDB.")


if __name__ == "__main__":
    ingest_pdf("data/sample.pdf")