# RAG Chatbot (LangChain + Google GenAI + HuggingFace + Pinecone + FastAPI)

A **Retrieval-Augmented Generation (RAG)** chatbot built using LangChain, Google Generative AI (Gemini), HuggingFace embeddings, and Pinecoe vectorstore for fast and efficient semantic search. A FastAPI backend powers the web interface or API-based interactions.

🚀 Features

- 🧠 RAG Pipeline using LangChain

- 🤖 Google Generative AI (Gemini) as the LLM

- 🔤 HuggingFace Embeddings for semantic text representation

- ⚡ Pinecone Vector Store for scalable similarity search

- 📄 Supports PDFs, text files and other document formats

- 🔍 Accurate retrieval from custom knowledge sources

- 🌐 FastAPI-based Web/API interface

- ⚙️ Easy configuration with .env

📚 Tech Stack

- LangChain

- langchain_google_genai – LLM (Gemini)

- langchain_huggingface – Embeddings

- Pinecone – Vectorstore

- python-dotenv

- pypdf, tiktoken, etc.

- Fastapi - For Web Interface

- Uvicorn – ASGI Server

🛠️ Installation & Setup

1️⃣ Clone the Repository

```bash
git clone <repository_url> # Replace with actual repository URL if available
cd <repository_name> # Repository Name
```

2️⃣ Create a Virtual/Conda Environment

```bash
# Create a new conda environment named 'rag_pinecone' with Python 3.11 (or your preferred version and your environment name)
conda create -n rag_pinecone python=3.11 -y
```

### Activate the environment

```bash
conda activate rag_pinecone
```

3️⃣ Install Required Libraries

```bash
pip install -r requirements.txt
```

🔐 Environment Variables

### Create a .env file:
```bash
GOOGLE_API_KEY=your_google_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=your_pinecone_env  
PINECONE_INDEX_NAME=your_index_name
```

🚀 Step 2 — Start the FastAPI Server
```bash 
uvicorn app:app --reload

#The API will be available at:
http://127.0.0.1:8000

#Interactive API docs (Swagger):
http://127.0.0.1:8000/docs

```

🧠 How the RAG Pipeline Works

1. User sends a question via API

2. Query is embedded using a HuggingFace embedding model

3. Pinecone retrieves top-k relevant document chunks

4. Retrieved context is passed to Gemini LLM

5. Gemini generates a final, context-aware answer


