# RAG Document Q&A
Ask questions from your own documents using Retrieval Augmented Generation.

## 🔍 What It Does
- Loads PDF or TXT documents
- Chunks text and creates embeddings
- FAISS vector search for retrieval
- LLM generates grounded answers

## 🤖 ML Model
- SentenceTransformers (all-MiniLM-L6-v2)
- FAISS IndexFlatIP for similarity search
- Claude/OpenAI for answer generation

## 🛠️ Technologies Used
- Python
- SentenceTransformers
- FAISS
- Anthropic / OpenAI API

## ▶️ How to Run
pip install sentence-transformers faiss-cpu anthropic pdfplumber
python rag.py

## 👩‍💻 Author
Rajshree - ML Engineer | Python Developer
