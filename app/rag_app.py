import os, sys, json, textwrap
import requests
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ---------------------- Config ----------------------
# Ollama server (you started it on 11435)
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://127.0.0.1:11435")
GEN_MODEL    = os.getenv("GEN_MODEL", "llama3.1:8b")

# Local CPU embedder (no Ollama embeddings)
# Good defaults: "sentence-transformers/all-MiniLM-L6-v2" (384-dim) or "BAAI/bge-small-en-v1.5" (768-dim)
ST_MODEL_NAME = os.getenv("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Chroma database dir
DB_DIR = os.path.join(os.path.dirname(__file__), "..", "db", "chroma")

# Retrieval settings
TOP_K = int(os.getenv("TOP_K", "4"))

# Prompt/system instructions (tight, no hallucinations)
SYSTEM = """You are a strict offline Compliance Analyst.
Use ONLY the provided context chunks (local documents). Do not invent content or citations.
If the answer is uncertain, say what to verify and which document to read next.

Output with these sections:
1) Applicable laws/clauses by jurisdiction
2) Why they apply (scope/definitions)
3) Concrete controls to implement (actionable)
4) Citations: file path and quoted snippet for each point (only from the given CONTEXT)
"""

# ---------------------- Helpers ----------------------
def die(msg: str):
    print(msg, file=sys.stderr)
    sys.exit(1)

def ensure_ollama_alive():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/version", timeout=10)
        r.raise_for_status()
    except Exception as e:
        die(f"Ollama not reachable at {OLLAMA_URL}. Start it (ollama serve). Error: {e}")

def load_st_model():
    try:
        model = SentenceTransformer(ST_MODEL_NAME)  # CPU by default
        return model
    except Exception as e:
        die(f"Failed loading SentenceTransformers model '{ST_MODEL_NAME}': {e}")

def embed_query(model, query: str):
    vec = model.encode([query], normalize_embeddings=False).tolist()[0]
    if not isinstance(vec, list) or not vec:
        die("Query embedding failed (empty vector).")
    return vec

def get_collection():
    try:
        client = chromadb.PersistentClient(path=DB_DIR, settings=Settings())
        coll = client.get_or_create_collection("compliance")
        return coll
    except Exception as e:
        die(f"Failed opening Chroma DB at {DB_DIR}: {e}")

def retrieve_chunks(collection, qvec, k=TOP_K, where=None):
    # where allows later filtering by metadata (e.g., {"jurisdiction":"CA"})
    res = collection.query(query_embeddings=[qvec], n_results=k, where=where)
    docs  = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    out = []
    for d, m in zip(docs, metas):
        path = (m or {}).get("path", "unknown")
        if not d or not isinstance(d, str): 
            continue
        out.append({"path": path, "text": d})
    return out

def build_context(chunks, max_chars=4000):
    lines, used = [], 0
    for i, ch in enumerate(chunks, start=1):
        snippet = " ".join(ch["text"].split())
        block = f"[{i}] {ch['path']}\n{snippet}\n\n"
        if used + len(block) > max_chars:
            break
        lines.append(block)
        used += len(block)
    return "".join(lines)

def generate_answer(prompt: str, context: str):
    full = f"""{SYSTEM}

CONTEXT:
{context}

USER:
{prompt}

Answer (be concise, with citations to the [#] entries):"""
    payload = {
        "model": GEN_MODEL,
        "prompt": full,
        "stream": True,  # stream tokens to avoid long blocking
        "options": {
            "num_ctx": 768,       # small ctx fits 3B on CPU
            "num_predict": 160,   # cap output
            "temperature": 0.2,
        },
    }
    with requests.post(f"{OLLAMA_URL}/api/generate",
                       json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        out = []
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            # each line is a small JSON object: {"response":"...","done":false}
            try:
                js = json.loads(line)
                if "response" in js:
                    out.append(js["response"])
                if js.get("done"):
                    break
            except Exception:
                # ignore any keepalives/partial lines
                continue
        return "".join(out).strip()

def pretty_print(question, answer, used_files):
    print("\n" + "="*80)
    print("QUESTION")
    print("-"*80)
    print(question.strip())
    print("\n" + "="*80)
    print("ANSWER")
    print("-"*80)
    print(answer.strip())
    print("\n" + "-"*80)
    if used_files:
        print("Sources (retrieved):")
        for p in sorted(set(used_files)):
            print(f" - {p}")
    print("="*80)

# ---------------------- Main ----------------------
def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python rag_app.py \"Your finance/compliance requirement question here\"")
        print("\nEnv vars (optional):")
        print("  OLLAMA_URL=http://127.0.0.1:11435")
        print("  GEN_MODEL=llama3.1:8b")
        print("  ST_MODEL=sentence-transformers/all-MiniLM-L6-v2")
        print("  TOP_K=12")
        sys.exit(1)

    question = sys.argv[1].strip()
    ensure_ollama_alive()
    st = load_st_model()
    qvec = embed_query(st, question)

    coll = get_collection()
    chunks = retrieve_chunks(coll, qvec, k=TOP_K)
    if not chunks:
        die("No chunks retrieved. Did you ingest documents into db/chroma?")

    context = build_context(chunks)
    used_files = [c["path"] for c in chunks]

    answer = generate_answer(question, context)
    pretty_print(question, answer, used_files)

if __name__ == "__main__":
    # Quiet Chroma telemetry if present
    os.environ["CHROMA_TELEMETRY_IMPLEMENTATION"] = "none"
    os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
    main()
