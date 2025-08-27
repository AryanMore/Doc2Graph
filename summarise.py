import os
import fitz  # PyMuPDF
import chromadb
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from graphiti_core import Graphiti
from datetime import datetime
from neo4j import GraphDatabase
from graphiti_core.llm_client.groq_client import GroqClient, LLMConfig
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from graphiti_core.embedder import EmbedderClient
from graphiti_core.cross_encoder import CrossEncoderClient
from graphiti_core.nodes import EpisodeType
import asyncio
from openai import OpenAI
# ==============================
# 1. Load environment variables
# ==============================
load_dotenv()

neo4j_uri = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
neo4j_user = os.getenv("NEO4J_USER", "neo4j")
neo4j_password = os.getenv("NEO4J_PASSWORD", "password123")
groq_key = os.getenv("GROQ_API_KEY")
openai_key = os.getenv("OPENAI_API_KEY")

# ==============================
# 2. Custom Embedding & Reranker
# ==============================
hf_embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

class CustomOpenAIEmbedder(EmbedderClient):
    """Custom embedder using OpenAI embeddings (text-embedding-3-small)."""
    def __init__(self, model="text-embedding-3-small", api_key=None):
        self.client = OpenAI(api_key=api_key or openai_key)
        self.model = model

    def embed(self, text: str) -> list[float]:
        resp = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return resp.data[0].embedding

    @classmethod
    def create(cls, **kwargs):
        return cls()

# HuggingFace cross-encoder setup (still local & free)
hf_cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

class CustomHFCrossEncoder(CrossEncoderClient):
    """Custom reranker using a local CrossEncoder model."""
    def rank(self, query: str, documents: list[str]) -> list[tuple[str, float]]:
        pairs = [[query, doc] for doc in documents]
        scores = hf_cross_encoder_model.predict(pairs)
        return list(zip(documents, [float(score) for score in scores]))

    @classmethod
    def create(cls, **kwargs):
        return cls()


print("Initializing Graphiti...")

graphiti = Graphiti(
    neo4j_uri,
    neo4j_user,
    neo4j_password,
    llm_client=GroqClient(
        config=LLMConfig(
            api_key=groq_key,
            model="llama-3.3-70b-versatile",
            small_model="llama-3.1-8b-instant"
        )
    ),
    embedder=CustomOpenAIEmbedder(model="text-embedding-3-small", api_key=openai_key),
    cross_encoder=CustomHFCrossEncoder()
)

# ==============================
# 3. Neo4j Connection Check
# ==============================
def check_neo4j_connection():
    try:
        driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        with driver.session() as session:
            result = session.run("RETURN 1 AS test")
            print("✅ Neo4j connected:", result.single()["test"])
        driver.close()
    except Exception as e:
        print("❌ Neo4j connection failed:", e)

check_neo4j_connection()

# ==============================
# 4. Chunking Functions
# ==============================
texts = []  # ✅ Global list for chunk text

def chunk_text(text, max_words=400, overlap=80):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        start += max_words - overlap
    return chunks

def pdf_to_chunks_pymupdf(file_path, max_words=700, overlap=50):
    doc = fitz.open(file_path)
    all_chunks = []
    global texts

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text") or ""
        chunks = chunk_text(text, max_words, overlap)
        for idx, chunk in enumerate(chunks):
            texts.append(chunk)
            all_chunks.append({
                "page_number": page_num + 1,
                "chunk_id": f"page{page_num+1}_chunk{idx+1}",
                "text": chunk
            })
    return all_chunks

# ==============================
# 5. Store in ChromaDB
# ==============================
def store_in_chromadb(chunks):
    client_db = chromadb.PersistentClient(path="chroma_storage")
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    embeddings = [embed_model.get_query_embedding(chunk["text"]) for chunk in chunks]
    collection = client_db.get_or_create_collection(name="pdf_chunks")

    collection.add(
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings,
        metadatas=[{"page_number": chunk["page_number"], "chunk_id": chunk["chunk_id"]} for chunk in chunks],
        ids=[chunk["chunk_id"] for chunk in chunks]
    )
    print(f"✅ Stored {len(chunks)} chunks in ChromaDB with LlamaIndex embeddings.")

# ==============================
# 6. Store in Graphiti (ASYNC)
# ==============================
async def store_in_graphiti(chunks):
    for chunk in chunks:
        try:
            await graphiti.add_episode(
                name=f"PDF_{chunk['chunk_id']}",
                episode_body=chunk["text"],
                source_description=f"PDF page {chunk['page_number']}",
                reference_time=datetime.now(),
                source=EpisodeType.message
            )
        except Exception as e:
            print(f"❌ Failed to add chunk {chunk['chunk_id']} to Graphiti:", e)
    print(f"✅ Stored {len(chunks)} chunks in Graphiti (Neo4j).")

# ==============================
# 7. Main processing pipeline
# ==============================
async def main():
    chunks = pdf_to_chunks_pymupdf("document.pdf")
    store_in_chromadb(chunks)
    await store_in_graphiti(chunks)

if __name__ == "__main__":
    asyncio.run(main())
