import os
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PyMuPDFReader
from llama_index.llms.groq import Groq
from llama_index.core import Settings
import chromadb

load_dotenv()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

documents = SimpleDirectoryReader(".", required_exts=[".pdf"], file_extractor={".pdf": PyMuPDFReader()}).load_data()
print(f"Loaded {len(documents)} pages")

chroma_client = chromadb.EphemeralClient()
chroma_collection = chroma_client.create_collection("tolf-docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
print("Index ready")

query_engine = index.as_query_engine()
question = "When was tolf founded?"
response = query_engine.query(question)
print(f"Q: {question}")
print(f"A: {response}")
