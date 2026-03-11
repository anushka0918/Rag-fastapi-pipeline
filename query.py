import os
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.gemini import Gemini

load_dotenv()

# --- CONFIGURATION ---
# Use the same local embedding model as ingestion (must match!)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Use Gemini as the LLM for generating answers
Settings.llm = Gemini(
    model="models/gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
)

# --- LOAD INDEX ---
print("📂 Loading knowledge base from ./storage ...")
storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)
query_engine = index.as_query_engine(similarity_top_k=5)
print("✅ Knowledge base loaded. Ask me anything about NSCLC / LUAD!\n")

# --- INTERACTIVE Q&A LOOP ---
print("Type your question below. Type 'exit' to quit.\n")
print("─" * 60)

while True:
    question = input("\n🔬 Your question: ").strip()

    if not question:
        continue
    if question.lower() in ("exit", "quit", "q"):
        print("\n👋 Goodbye!")
        break

    print("\n⏳ Thinking...\n")
    try:
        response = query_engine.query(question)
        print(f"🤖 Gemini Answer:\n{response}\n")
        print("─" * 60)
    except Exception as e:
        print(f"❌ Error: {e}")
