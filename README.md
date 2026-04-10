# 🔍 RAG Document Q&A — Embeddings + FAISS + LLM

Ask natural-language questions about your own documents using Retrieval Augmented Generation.

## 📁 Folder Structure
```
4_rag_document_qa/
├── rag.py            # Chunking → embeddings → FAISS → generation pipeline
├── docs/             # Put your .txt or .pdf files here
├── requirements.txt
└── README.md
```

## 🚀 Setup & Run
```bash
pip install -r requirements.txt

# (Optional) Add documents
cp your_file.pdf docs/

# Set API key for LLM-powered answers (optional)
export ANTHROPIC_API_KEY=sk-ant-...

# Run
python rag.py
```

## 🧠 What You'll Learn
- Chunking strategies for documents
- Sentence embeddings with sentence-transformers
- FAISS vector similarity search
- RAG pipeline end-to-end
- Prompt engineering for grounded Q&A
