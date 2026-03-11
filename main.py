import os
from typing import Any, Optional, Sequence
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.llms import CustomLLM, CompletionResponse, CompletionResponseGen, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# title is just metadata for API documentation.
app = FastAPI(title="NSCLC Knowledge Pipeline API")

# --- CUSTOM GEMINI LLM (using new google-genai SDK) ---
# We define our own wrapper so we bypass the startup model-validation
# call that the old llama_index.llms.gemini package makes.
class GeminiLLM(CustomLLM):
    model_name: str = "gemini-2.5-flash"
    context_window: int = 100000
    num_output: int = 2048

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            model_name=self.model_name,
        )

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return CompletionResponse(text=response.text)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        # Fallback: non-streaming for simplicity
        resp = self.complete(prompt, **kwargs)
        def gen():
            yield CompletionResponse(text=resp.text, delta=resp.text)
        return gen()

# --- LLAMAINDEX CONFIGURATION ---
# Use the same local embedding model as ingestion
# global configuration class of llamaindex
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Use our custom Gemini wrapper (no startup API validation call)
Settings.llm = GeminiLLM()

# --- LOAD INDEX ---
PERSIST_DIR = "./storage"
if not os.path.exists(PERSIST_DIR):
    raise RuntimeError(f"Storage directory {PERSIST_DIR} not found. Run ingestion.py first!")

print("📂 Loading knowledge base from ./storage ...")
# loads the storage system for your vector database.

# Internally it does something like:    
# Internally it does something like:

# 1. Open the storage folder
# 2. Load document store
# 3. Load vector store
# 4. Load metadata store
# 5. Combine them into one object
storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
# loads the vector index into memory.
# This function reconstructs the vector index from stored data.

# Steps inside it:

# 1. Read stored vectors
# 2. Read stored documents
# 3. Rebuild vector index structure
# 4. Create Index object
# The index is the searchable structure built from the stored data.
index = load_index_from_storage(storage_context)
# It builds a QueryEngine object.

# That object contains:

# retriever
# LLM
# prompt builder
# response generator
# The index object belongs to a class like:

# VectorStoreIndex
query_engine = index.as_query_engine(similarity_top_k=5)
print("✅ Knowledge base loaded.")

# --- API MODELS ---
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

# --- ENDPOINTS ---
@app.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        # runs entire rag pipeline
        response = query_engine.query(request.question)
        return QueryResponse(answer=str(response))
    except Exception as e:
        print(f"❌ Error during query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Server static files (HTML/CSS/JS)
# This will serve static/index.html at the root URL
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
