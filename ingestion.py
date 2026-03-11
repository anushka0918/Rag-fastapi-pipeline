import os
import json
import pandas as pd
from Bio import Entrez
from pybioportal import clinical_data as cd
import requests
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from dotenv import load_dotenv

load_dotenv()  # Loads variables from .env into os.environ

# --- CONFIGURATION ---
Entrez.email = os.getenv("NCBI_EMAIL")       # Set in .env
CGC_TOKEN = os.getenv("CGC_TOKEN")            # Set in .env
# OPENAI_API_KEY is auto-read from environment by LlamaIndex

# --- OUTPUT DIRECTORIES ---
DIRS = [
    "./data_raw/research",
    "./data_raw/clinical_stats",
    "./data_raw/genomics",
    "./data_raw/guidelines",
]
for d in DIRS:
    os.makedirs(d, exist_ok=True)


def fetch_ncbi_to_disk(query="Non-Small Cell Lung Cancer", max_results=10):
    """Fetches PubMed abstracts and saves as .txt files."""
    try:
        handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
        record = Entrez.read(handle)
        ids = record["IdList"]

        if not ids:
            print("⚠️  No NCBI results found for query.")
            return

        # Connects to PubMed using Biopython. It searches for "Non-Small Cell Lung Cancer", grabs the XML results,
        # extracts just the text abstracts, and saves them as plain .txt files in your /research folder.
        for pmid in ids:
            fetch_handle = Entrez.efetch(db="pubmed", id=pmid, rettype="abstract", retmode="text")
            abstract = fetch_handle.read()
            with open(f"./data_raw/research/pubmed_{pmid}.txt", "w", encoding="utf-8") as f:
                f.write(abstract)

        print(f"✅ Saved {len(ids)} NCBI abstracts.")

    except Exception as e:
        print(f"❌ Failed to fetch NCBI data: {e}")


# Grabs the clinical patient survival data and saves it as a .md (Markdown) table. 
# LLMs are specifically trained to read Markdown, 
# so this makes your bot much smarter at reading data tables.

def fetch_cbio_to_disk(study_id="luad_tcga"):
    """Fetches cBioPortal clinical data and saves as Markdown."""
    try:
        # Fetching common clinical attributes
        df = cd.fetch_all_clinical_data_in_study(study_id=study_id, clinical_data_type="PATIENT")

        if df is None or df.empty:
            print(f"⚠️  No cBioPortal data returned for study: {study_id}")
            return

        # Convert to Markdown so the LLM understands the table structure
        md_table = df.head(50).to_markdown()
        with open(f"./data_raw/clinical_stats/{study_id}_summary.md", "w", encoding="utf-8") as f:
            f.write(f"# Clinical Data for {study_id}\n\n")
            f.write(md_table)

        print(f"✅ Saved cBioPortal data for {study_id}.")

    except Exception as e:
        print(f"❌ Failed to fetch cBioPortal data: {e}")

# Pings the open GDC API for project statistics and saves it as a raw .json file.
def fetch_gdc_summary_to_disk():
    """Fetches high-level GDC project stats to JSON."""
    url = "https://api.gdc.cancer.gov/projects/TCGA-LUAD"
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()  # Raises HTTPError for 4xx/5xx responses

        with open("./data_raw/genomics/gdc_luad_summary.json", "w", encoding="utf-8") as f:
            json.dump(response.json(), f, indent=4)

        print("✅ Saved GDC project summary.")

    except requests.exceptions.Timeout:
        print("❌ GDC request timed out.")
    except requests.exceptions.HTTPError as e:
        print(f"❌ GDC returned an error: {e.response.status_code} {e.response.reason}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to fetch GDC data: {e}")


def fetch_cgc_files_to_disk(project="sharma_anushkaaaa/nsclc-data"):
    """
    Fetches a list of files from the Cancer Genomics Cloud (CGC)
    using the Seven Bridges API and saves the metadata as JSON.

    Set CGC_TOKEN in your .env file.
    Replace 'your-cgc-project-id' with your actual CGC project ID, e.g. 'username/project-name'.
    """
    if not CGC_TOKEN:
        print("⚠️  CGC_TOKEN not set in .env — skipping CGC fetch.")
        return

    url = "https://cgc-api.sbgenomics.com/v2/files"
    headers = {
        "X-SBG-Auth-Token": CGC_TOKEN,
        "Content-Type": "application/json",
    }
    params = {"project": project, "limit": 50}

    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        response.raise_for_status()

        files_data = response.json()
        out_path = "./data_raw/genomics/cgc_files.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(files_data, f, indent=4)

        count = len(files_data.get("items", []))
        print(f"✅ Saved {count} CGC file records to {out_path}.")

    except requests.exceptions.Timeout:
        print("❌ CGC request timed out.")
    except requests.exceptions.HTTPError as e:
        print(f"❌ CGC returned an error: {e.response.status_code} {e.response.reason}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to fetch CGC data: {e}")


def build_knowledge_base():
    """Tells LlamaIndex to read the folders and create the 'Brain'."""
    try:
        # Use a free local HuggingFace embedding model (no API key required)
        Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        Settings.llm = None  # No LLM needed for indexing

        # recursive=True ensures it looks into all subfolders
        documents = SimpleDirectoryReader("./data_raw", recursive=True).load_data()

        if not documents:
            print("⚠️  No documents found in ./data_raw — index not built.")
            return

        index = VectorStoreIndex.from_documents(documents)

        # Persist the index to the /storage folder
        index.storage_context.persist(persist_dir="./storage")
        print("🚀 Knowledge base is live in ./storage")

    except Exception as e:
        print(f"❌ Failed to build knowledge base: {e}")


# --- EXECUTION ---
if __name__ == "__main__":
    # 1. Manually drop your NCCN PDFs into ./data_raw/guidelines/

    # 2. Run API fetches
    fetch_ncbi_to_disk()
    fetch_cbio_to_disk()
    fetch_gdc_summary_to_disk()
    fetch_cgc_files_to_disk()   # Uses CGC_TOKEN from .env

    # 3. Build the index
    build_knowledge_base()