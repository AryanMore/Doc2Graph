from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="multi_modal_rag",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Include everything
data = vectorstore.get(include=["embeddings", "documents", "metadatas"])

print(f"Total records: {len(data['ids'])}")

for i in range(len(data["ids"])):
    print(f"\n--- Record {i+1} ---")
    print("Chroma ID:", data["ids"][i])
    
    # Safe document printing
    doc_text = data["documents"][i] or "None"
    print("Summary Text:", doc_text[:200] if doc_text != "None" else "None")
    
    # Safe metadata printing
    meta = data["metadatas"][i] or {}
    print("Metadata:", meta)
    
    # Safe embedding printing
    emb = data["embeddings"][i]
    print("Embedding length:", len(emb) if emb is not None else "None")
