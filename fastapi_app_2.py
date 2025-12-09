"""Let’s enhance the folder-watching RAG system to detect duplicates and only index new or modified files. We can do this by keeping a hash of each file’s content in memory (or optionally in Pinecone metadata) and only ingest files whose hash has changed."""

#Import Required Libraries
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from pathlib import Path
from threading import Thread
import time
import hashlib

# LangChain v0.3.27 imports
from langchain.chains import RetrievalQA
from langchain_google_genai import GoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.vectorstores import Pinecone
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader, PyPDFLoader

import pinecone

# ----------------------
# ENV VARIABLES
# ----------------------
# os.environ["PINECONE_API_KEY"] = "<your-pinecone-api-key>"
# os.environ["PINECONE_ENV"] = "<your-pinecone-env>"
# os.environ["GOOGLE_API_KEY"] = "<your-google-genai-key>"

DOCS_PATH = "docs"

# ----------------------
# INITIALIZE PINECONE
# ----------------------
pinecone.init(
    api_key=os.environ["PINECONE_API_KEY"],
    environment=os.environ["PINECONE_ENV"]
)
INDEX_NAME = "rag-demo"

if INDEX_NAME not in pinecone.list_indexes():
    pinecone.create_index(INDEX_NAME, dimension=384)
index = pinecone.Index(INDEX_NAME)

# ----------------------
# HUGGING FACE EMBEDDINGS
# ----------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ----------------------
# VECTORSTORE
# ----------------------
vectorstore = Pinecone(
    index=index,
    embedding_function=embedding_model.embed_query,
    text_key="text"
)

# ----------------------
# HELPER: FILE HASH
# ----------------------
def file_hash(file_path: str) -> str:
    """Compute SHA256 hash of a file"""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

# Store known file hashes
file_hashes = {}

# ----------------------
# DOCUMENT INGESTION WITH DUPLICATE CHECK
# ----------------------
def load_documents_from_folder(folder_path: str):
    docs = []
    folder = Path(folder_path)
    for file in folder.glob("*"):
        if file.suffix.lower() not in [".txt", ".pdf"]:
            continue
        current_hash = file_hash(file)
        if file_hashes.get(file.name) == current_hash:
            continue  # skip unchanged file
        loader = TextLoader(str(file)) if file.suffix.lower() == ".txt" else PyPDFLoader(str(file))
        loaded_docs = loader.load()
        for doc in loaded_docs:
            doc.metadata["source"] = file.name
        docs.extend(loaded_docs)
        file_hashes[file.name] = current_hash
    return docs

def ingest_documents():
    documents = load_documents_from_folder(DOCS_PATH)
    if documents:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        texts = text_splitter.split_documents(documents)
        vectorstore.add_documents(texts)
        print(f"[INFO] Indexed {len(texts)} new/updated documents.")

# Initial ingestion
ingest_documents()

# ----------------------
# GOOGLE GENERATIVE AI LLM
# ----------------------
llm = GoogleGenerativeAI(
                    model = "gemini-2.0-flash",
                    temperature = 0.3,
                    max_tokens = 300,
                    google_api_key = "your api key"

                )

# ----------------------
# RAG CHAIN
# ----------------------
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = """
Use the following context to answer the question.
Context: {context}
Question: {question}
Answer:
"""
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)

# ----------------------
# FOLDER WATCHER THREAD
# ----------------------
def watch_folder(folder_path: str, interval: int = 10):
    """Polls the folder every `interval` seconds and ingests new/modified files"""
    while True:
        time.sleep(interval)
        ingest_documents()

# Start folder watcher in a background thread
watcher_thread = Thread(target=watch_folder, args=(DOCS_PATH,), daemon=True)
watcher_thread.start()

# ----------------------
# FASTAPI APP
# ----------------------
app = FastAPI(title="RAG API with LangChain, Pinecone, HF, Google GenAI")

class QueryRequest(BaseModel):
    question: str

class SourceDocument(BaseModel):
    text: str
    source: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]

@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    try:
        result = rag_chain({"query": request.question})
        sources = [
            SourceDocument(
                text=doc.page_content,
                source=doc.metadata.get("source", "unknown")
            )
            for doc in result["source_documents"]
        ]
        return QueryResponse(answer=result["result"], sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ----------------------
# RUN FASTAPI
# ----------------------
# uvicorn app:app --reload
