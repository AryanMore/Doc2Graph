import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import time
import re

# === CONFIG ===
PERSIST_DIR = "chroma_storage"  # ChromaDB persistence folder
COLLECTION_NAME = "pdf_chunks"  # Must match the name used in summarize.py
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Three Groq API keys
# API_KEYS = [
#     "",
#     "",
#     ""
# ]
current_key_index = 0

# === Load Embeddings === (only once)
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# === Load ChromaDB Vector Store === (only once)
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR
)

# === Create Retriever ===
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# === Function to Initialize LLM with a given key ===
def init_llm(api_key):
    os.environ["GROQ_API_KEY"] = api_key
    return ChatGroq(model_name="llama3-70b-8192", temperature=0)

# Initial LLM
llm = init_llm(API_KEYS[current_key_index])

# === Parse Retrieved Docs ===
def parse_text_docs(docs: list[Document]):
    return {
        "texts": [doc.page_content for doc in docs],
        "metadatas": [doc.metadata for doc in docs]
    }

# === Build Prompt ===
def build_prompt(kwargs):
    docs = kwargs["context"]["texts"]
    user_question = kwargs["question"]
    context_text = "\n".join(docs)
    return f"""You are an expert polite assistant.
Answer the question strictly based on the following PDF content. 
Do not start with phrases like "According to the policy" or "The document states".

Context:
{context_text}

Question:
{user_question}

Answer:
"""

# === Build Chain ===
def get_chain():
    return (
        {
            "context": retriever | RunnableLambda(parse_text_docs),
            "question": RunnablePassthrough(),
        }
        | RunnableLambda(build_prompt)
        | llm
        | StrOutputParser()
    )

chain = get_chain()

# === Public Function with 3-Key Rotation ===
def query_rag(question: str) -> str:
    global current_key_index, llm, chain
    attempts = 0

    while True:
        try:
            return chain.invoke(question)

        except Exception as e:
            error_message = str(e)

            if "rate limit" in error_message.lower() or "429" in error_message:
                wait_time = 60  # default fallback
                match = re.search(r"retry after (\d+)", error_message, re.IGNORECASE)
                if match:
                    wait_time = int(match.group(1))

                print(f"⚠️ Rate limit reached for API key {current_key_index + 1}.")

                # Rotate to next API key
                current_key_index = (current_key_index + 1) % len(API_KEYS)

                if current_key_index == 0:
                    print(f"⏳ All keys hit limit. Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"🔄 Switching to API key {current_key_index + 1}...")

                # Reinitialize LLM with the new key
                llm = init_llm(API_KEYS[current_key_index])
                chain = get_chain()
                continue  # Retry with new key

            # If it's a different error, raise it
            raise e



# === Manual Test ===
# if __name__ == "__main__":
#     test_q = "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?"
#     print("ANSWER:", query_rag(test_q))
