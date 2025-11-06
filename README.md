# 🧠 Local Compliance RAG (Ollama + Chroma + SentenceTransformers)

Offline Retrieval-Augmented Generation system that answers compliance questions using your own documents.
# Local Compliance RAG (Ollama + Chroma + ST)

Local-only RAG:
- Embeddings: SentenceTransformers (CPU)
- Retrieval: Chroma (persistent)
- Generation: Ollama (e.g., `llama3.2:3b`)

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Folders
pgsql
Copy code
rag-local/
  app/
    ingest.py
    rag_app.py
  data/
    compliance/    # put PDFs/TXT here (not committed)
  db/              # Chroma index (not committed)

Ingest (powershell)
python app\ingest.py

Ask a question (Powershell)
$env:OLLAMA_URL = "http://127.0.0.1:11435"
$env:GEN_MODEL = "llama3.2:3b"
python app\rag_app.py "Which privacy and compliance obligations apply if customer data is stored with a third-party processor in the EU?"


-- Everything runs offline. Do not commit your real compliance PDFs.
