# 💡 Lessons Learned While Building Local Compliance RAG
💡 Lessons Learned While Building Local Compliance RAG

1. **Ollama Stability**
   - Ollama needs explicit host/port binding (`127.0.0.1:11435`).
   - Avoid port 11434 conflicts; terminate ghost processes first.

2. **Embeddings**
   - Ollama’s built-in embedding models (like `nomic-embed-text`) may fail silently.
   - Using `SentenceTransformers` locally is faster, reliable, and offline-friendly.

3. **Temperature Tuning**
   - Low temperature (≈0.2) = deterministic compliance output.
   - Higher values = narrative style but more hallucination.

4. **Performance**
   - `llama3.2:3b` is a sweet spot between accuracy and CPU load.
   - `num_ctx=768` ensures RAG context fits within 8GB RAM systems.

5. **ChromaDB Pitfalls**
   - Telemetry errors are harmless but noisy; disable via env vars.
   - Reset collection occasionally during schema changes.

6. **Data Hygiene**
   - Keep PDFs text-extractable; scanned docs = garbage chunks.
   - Docx and txt files ingest cleanly.

7. **Debugging RAG**
   - If retrieval fails, verify embeddings with a small dummy text.
   - A single empty embedding halts ingestion (better to skip).

8. **Learning Outcomes**
   - RAG is not “plug and play”; context quality drives everything.
   - The pipeline clarified the importance of preprocessing and model selection.

9. **Git Hygiene**
   - Never commit `.venv` or `db/` (Torch DLLs >100MB break GitHub).
   - Always use `.gitignore` with strict exclusions.

---

## Next Steps
- Experiment with hybrid retrieval (semantic + keyword).
- Integrate DeepSeek for multi-vector cross-verification.
- Build an “explain” mode to trace chunk sources visually.
