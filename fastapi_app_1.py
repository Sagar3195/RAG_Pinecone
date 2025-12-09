"""let’s make the FastAPI RAG app automatically ingest all documents from a folder (docs/) and index them in Pinecone. We’ll support both .txt and .pdf files. PDF support will use PyPDF2 for reading text."""
# app.py
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from pathlib import Path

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
# Set these in your environment
# os.environ["PINECONE_API_KEY"] = "<your-pinecone-api-key>"
# os.environ["PINECONE_ENV"] = "<your-pinecone-env>"
# os.environ["GOOGLE_API_KEY"] = "<your-google-genai-key>"

DOCS_PATH = "docs"  # folder containing documents

# ----------------------
# INITIALIZE PINECONE
# ----------------------
pinecone.init(
    api_key=os.environ["PINECONE_API_KEY"],
    environment=os.environ["PINECONE_ENV"]
)
INDEX_NAME = "rag-demo"

if INDEX_NAME not in pinecone.list_indexes():
    pinecone.create_index(INDEX_NAME, dimension=384)  # embedding dim for all-MiniLM-L6-v2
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
# DOCUMENT INGESTION
# ----------------------
def load_documents_from_folder(folder_path: str):
    docs = []
    folder = Path(folder_path)
    for file in folder.glob("*"):
        if file.suffix.lower() == ".txt":
            loader = TextLoader(str(file))
        elif file.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file))
        else:
            continue
        loaded_docs = loader.load()
        # add filename as source metadata
        for doc in loaded_docs:
            doc.metadata["source"] = file.name
        docs.extend(loaded_docs)
    return docs

documents = load_documents_from_folder(DOCS_PATH)

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

# Add documents to Pinecone
vectorstore.add_documents(texts)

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
"""POST http://127.0.0.1:8000/query
{
  "question": "What is Retrieval-Augmented Generation?"
}
"""



