from fastapi import FastAPI, UploadFile, File
from pypdf import PdfReader
from app.rag import ingest_text
import io
import uuid
from pydantic import BaseModel
from app.rag import ingest_text, query_collection


app = FastAPI(title="RAG API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    contents = await file.read()
    reader = PdfReader(io.BytesIO(contents))

    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text()

    # Simple chunking — every 500 characters
    chunks = [full_text[i:i + 500] for i in range(0, len(full_text), 500)]
    doc_id = str(uuid.uuid4())

    count = ingest_text(chunks, doc_id)
    return {"doc_id": doc_id, "chunks_stored": count}

class QueryRequest(BaseModel):
    question: str

@app.post("/query")
def query(request: QueryRequest):
    answer = query_collection(request.question)
    return {"answer": answer}