# RAG Pipeline — Document Q&A

A Retrieval-Augmented Generation (RAG) pipeline that loads PDF documents into a ChromaDB vector store and answers natural language questions over them, powered by LlamaIndex and Groq's Llama 3.3 70B model.

## How it works

1. PDFs are loaded and chunked using PyMuPDF
2. Chunks are embedded with `BAAI/bge-small-en-v1.5` (HuggingFace, runs locally)
3. Embeddings are stored in a ChromaDB in-memory vector store
4. LlamaIndex query engine retrieves relevant chunks and generates answers via Groq LLM

## Files

| File | Purpose |
|---|---|
| `rag.py` | CLI: load PDFs and run a single query |
| `app.py` | Streamlit chat UI for multi-turn conversation over documents |

## Tech stack

- **LlamaIndex** — document loading, indexing, query engine
- **ChromaDB** — vector store
- **HuggingFace Embeddings** — `BAAI/bge-small-en-v1.5` (local, no API key needed)
- **Groq / Llama 3.3 70B** — LLM inference
- **PyMuPDF** — PDF parsing
- **Streamlit** — chat UI
- **python-dotenv** — environment variable management

## Setup

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install llama-index llama-index-vector-stores-chroma llama-index-embeddings-huggingface llama-index-readers-file llama-index-llms-groq chromadb pymupdf streamlit python-dotenv
   ```
3. Add your PDF files to the project directory
4. Create a `.env` file:
   ```
   GROQ_API_KEY=your_key_here
   ```
5. Run the CLI:
   ```bash
   python rag.py
   ```
   Or run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
