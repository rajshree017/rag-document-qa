"""
RAG (Retrieval Augmented Generation) — Document Q&A
------------------------------------------------------
Ask questions about any PDF/text documents using embeddings + FAISS + an LLM.

Requirements: set ANTHROPIC_API_KEY or OPENAI_API_KEY in environment.
"""

import os, glob
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Optional: use openai or anthropic for generation ────────
try:
    import anthropic
    USE_ANTHROPIC = True
except ImportError:
    USE_ANTHROPIC = False

# ── Config ──────────────────────────────────────────────────
EMBED_MODEL   = "all-MiniLM-L6-v2"   # fast & good quality
CHUNK_SIZE    = 500                    # characters per chunk
CHUNK_OVERLAP = 50
TOP_K         = 5                      # retrieved chunks per query
DOCS_DIR      = "docs"                 # put your .txt or .pdf files here

# ── Text chunking ─────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 50]

# ── Load documents ────────────────────────────────────────────
def load_docs(folder: str) -> List[str]:
    texts = []
    for path in glob.glob(os.path.join(folder, "*.txt")):
        texts.append(Path(path).read_text(encoding="utf-8", errors="ignore"))
    try:
        import pdfplumber
        for path in glob.glob(os.path.join(folder, "*.pdf")):
            with pdfplumber.open(path) as pdf:
                texts.append("\n".join(p.extract_text() or "" for p in pdf.pages))
    except ImportError:
        pass
    if not texts:
        # Demo: use a sample paragraph if docs/ is empty
        texts = [
            "Machine learning is a subset of artificial intelligence that gives systems "
            "the ability to automatically learn and improve from experience without being "
            "explicitly programmed. It focuses on developing computer programs that can "
            "access data and use it to learn for themselves.",
        ]
        print("[INFO] No documents found in docs/ — using demo text.")
    return texts

# ── Build FAISS index ────────────────────────────────────────
def build_index(chunks: List[str], model: SentenceTransformer):
    print(f"[INFO] Encoding {len(chunks)} chunks...")
    embeddings = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner Product = cosine sim on normalised vectors
    index.add(embeddings.astype(np.float32))
    return index, embeddings

# ── Retrieve ──────────────────────────────────────────────────
def retrieve(query: str, index, chunks: List[str], model: SentenceTransformer) -> List[str]:
    q_emb = model.encode([query], normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q_emb, TOP_K)
    return [chunks[i] for i in ids[0] if i < len(chunks)]

# ── Generate answer ───────────────────────────────────────────
def generate(query: str, context_chunks: List[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    prompt  = (
        f"Answer the question using ONLY the context below.\n"
        f"If the answer is not in the context, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )

    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
    if api_key and USE_ANTHROPIC and os.getenv("ANTHROPIC_API_KEY"):
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    else:
        # Fallback: just show retrieved context (no LLM needed)
        return f"[Retrieved context — set ANTHROPIC_API_KEY for LLM answers]\n\n{context_chunks[0][:400]}..."

# ── Main loop ─────────────────────────────────────────────────
def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    texts  = load_docs(DOCS_DIR)
    chunks = []
    for t in texts:
        chunks.extend(chunk_text(t))
    print(f"[INFO] Total chunks: {len(chunks)}")

    model = SentenceTransformer(EMBED_MODEL)
    index, _ = build_index(chunks, model)
    print("\n✅ Index ready! Type your question (or 'quit' to exit)\n")

    while True:
        query = input("❓ Question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        hits   = retrieve(query, index, chunks, model)
        answer = generate(query, hits)
        print(f"\n💡 Answer:\n{answer}\n{'─'*60}\n")

if __name__ == "__main__":
    main()
