import os, re, uuid, glob
from tqdm import tqdm
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from docx import Document

# ---- Config ---------------------------------------------------------------
DB_DIR   = os.path.join(os.path.dirname(__file__), "..", "db", "chroma")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "compliance")
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
MIN_CHARS = 40

# Use a local CPU embedder (100% offline)
# Good defaults: "sentence-transformers/all-MiniLM-L6-v2" (384-dim) or "BAAI/bge-small-en-v1.5" (768-dim)
ST_MODEL_NAME = os.getenv("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

from sentence_transformers import SentenceTransformer
_st = SentenceTransformer(ST_MODEL_NAME)   # CPU by default

def read_pdf(path):
    out = []
    with open(path, "rb") as f:
        pdf = PdfReader(f)
        for p in pdf.pages:
            out.append(p.extract_text() or "")
    return "\n".join(out)

def read_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def chunk(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    toks = re.split(r"\s+", text or "")
    start, parts = 0, []
    while start < len(toks):
        end = min(start + size, len(toks))
        parts.append(" ".join(toks[start:end]))
        if end == len(toks): break
        start = max(end - overlap, 0)
    return [p for p in parts if p and len(p.strip()) >= MIN_CHARS]

def embed_batch(texts):
    # returns list[list[float]]
    return _st.encode(texts, normalize_embeddings=False).tolist()

def main():
    print(f"[ingest] Using SentenceTransformers model: {ST_MODEL_NAME}")
    print(f"[ingest] DATA_DIR={os.path.abspath(DATA_DIR)}")
    print(f"[ingest] DB_DIR={os.path.abspath(DB_DIR)}")

    client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(allow_reset=True))
    collection = client.get_or_create_collection("compliance")

    patterns = ("*.pdf", "*.docx", "*.txt", "*.md")
    files = []
    for ext in patterns:
        files.extend(glob.glob(os.path.join(DATA_DIR, ext)))
    print(f"[ingest] Found {len(files)} files.")

    total_chunks, total_kept = 0, 0
    for fp in tqdm(files, desc="Indexing"):
        try:
            if fp.lower().endswith(".pdf"):
                raw = read_pdf(fp)
            elif fp.lower().endswith(".docx"):
                raw = read_docx(fp)
            else:
                raw = read_txt(fp)
        except Exception as e:
            print(f"!! Failed to read {fp}: {e}")
            continue

        parts = chunk(raw)
        total_chunks += len(parts)
        if not parts:
            print(f"-- Skipped {os.path.basename(fp)} (no sizable text)")
            continue

        vecs = embed_batch(parts)
        ids = [str(uuid.uuid4()) for _ in parts]
        metas = [{"path": fp} for _ in parts]

        collection.add(ids=ids, embeddings=vecs, documents=parts, metadatas=metas)
        total_kept += len(vecs)
        print(f"[ingest] Indexed {len(vecs)}/{len(parts)} chunks from {os.path.basename(fp)}")

    print(f"[ingest] Done. Kept {total_kept} embeddings out of {total_chunks} chunks.")

if __name__ == "__main__":
    # silence Chroma telemetry noise
    os.environ["CHROMA_TELEMETRY_IMPLEMENTATION"] = "none"
    os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
    main()
