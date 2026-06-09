import os
import streamlit as st
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PyMuPDFReader
from llama_index.llms.groq import Groq
from llama_index.core import Settings
import chromadb


@st.cache_resource
def load_rag_engine():
    load_dotenv()

    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

    documents = SimpleDirectoryReader(
        ".", required_exts=[".pdf"], file_extractor={".pdf": PyMuPDFReader()}
    ).load_data()

    chroma_client = chromadb.EphemeralClient()
    chroma_collection = chroma_client.create_collection("tolf-chat")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)

    return index.as_chat_engine(chat_mode="context")


st.title("Tolf Document Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("Ask a question about Tolf..."):
    chat_engine = load_rag_engine()
    response = chat_engine.chat(prompt)

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": str(response)})

    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        st.write(str(response))
