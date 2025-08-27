from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import document_download
import summarise
import rag_pipeline
import asyncio
import json
import os
import shutil
import ngrok

# === Config ===
TEAM_TOKEN = "47e9a5384ea8cd93dc7413a000bafb17648b5e94297d0caf64d88b48e042a666"
PERSIST_DIR = "chroma_storage"
# === FastAPI app ===
app = FastAPI()

class HackrxRequest(BaseModel):
    documents: str
    questions: list[str]

async def run_queries_parallel(questions):
    """Run all RAG queries in parallel using asyncio."""
    loop = asyncio.get_event_loop()
    tasks = [loop.run_in_executor(None, rag_pipeline.query_rag, q) for q in questions]
    return await asyncio.gather(*tasks)

@app.post("/hackrx/run")
async def hackrx_run(request: HackrxRequest, authorization: str = Header(...)):
    # ✅ Auth check
    if authorization != f"Bearer {TEAM_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    print("✅ Step 1: Downloading PDF...")
    pdf_path = document_download.downloader(request.documents)
    print(f"📄 PDF saved at: {pdf_path}")

    print("✅ Step 2: Summarizing & Storing in Chroma...")
    summarise.process_and_store(pdf_path)
    print("📦 Chunks stored in vector DB")

    print("✅ Step 3: Running RAG queries in parallel...")
    try:
        answers = await run_queries_parallel(request.questions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG answering failed: {str(e)}")

    print("✅ Step 4: All queries processed successfully")
    with open("answers_output.json", "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=4, ensure_ascii=False)
    
    try:
        if os.path.exists("document.pdf"):
            os.remove("document.pdf")
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)  # delete Chroma storage folder
        print("🗑️ Cleanup complete.")
    except Exception as cleanup_error:
        print(f"⚠️ Cleanup failed: {cleanup_error}")
    
    return {"answers": answers}

# === Run locally ===
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_setting:app", host="0.0.0.0", port=5000, reload=True)
