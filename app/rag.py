import chromadb
from app.embeddings import get_embeddings
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = chromadb.PersistentClient(path="./chroma_store")
collection = client.get_or_create_collection(name="documents")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ingest_text(chunks: list[str], doc_id: str):
    embeddings = get_embeddings(chunks)
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )
    return len(chunks)

def query_collection(question: str, n_results: int = 3) -> str:
    embeddings = get_embeddings([question])
    results = collection.query(
        query_embeddings=embeddings,
        n_results=n_results
    )
    chunks = results["documents"][0]
    context = "\n\n".join(chunks)

    response = groq_client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer the user's question using ONLY the context provided. If the answer is not in the context, say you don't know."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ],
        model="llama-3.3-70b-versatile"
    )
    return response.choices[0].message.content