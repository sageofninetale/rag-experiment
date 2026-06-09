import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PyMuPDFReader
from llama_index.llms.groq import Groq
from llama_index.core import Settings
import chromadb

load_dotenv()

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="centered")

st.title("📄 RAG Document Assistant")
st.caption("Upload one or more PDFs, then ask questions about them.")


def build_chat_engine(pdf_paths: list[str]):
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

    reader = PyMuPDFReader()
    documents = []
    for path in pdf_paths:
        documents.extend(reader.load_data(path))

    chroma_client = chromadb.EphemeralClient()
    chroma_collection = chroma_client.create_collection("rag-docs")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    return index.as_chat_engine(chat_mode="context")


uploaded_files = st.file_uploader(
    "Upload PDF documents", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    file_key = "_".join(sorted(f.name for f in uploaded_files))

    if st.session_state.get("loaded_key") != file_key:
        with st.spinner(f"Indexing {len(uploaded_files)} document(s)..."):
            tmp_paths = []
            tmp_dir = tempfile.mkdtemp()
            for f in uploaded_files:
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.read())
                tmp_paths.append(path)

            st.session_state.chat_engine = build_chat_engine(tmp_paths)
            st.session_state.messages = []
            st.session_state.loaded_key = file_key

        st.success(f"Indexed {len(uploaded_files)} document(s). Ask away!")

    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        chat_engine = st.session_state.chat_engine
        response = chat_engine.chat(prompt)

        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append({"role": "assistant", "content": str(response)})

        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            st.write(str(response))
else:
    st.info("Upload one or more PDF files above to get started.")
