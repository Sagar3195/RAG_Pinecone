# Import Required Libraries
import os
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from langchain.vectorstores import Pinecone
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pinecone
from transformers import pipeline

# ----------------------
# ENVIRONMENT VARIABLES
# ----------------------
# Set your API keys as environment variables
# os.environ["PINECONE_API_KEY"] = "your-pinecone-api-key"
# os.environ["PINECONE_ENV"] = "your-pinecone-environment"
# os.environ["GOOGLE_API_KEY"] = "your-google-api-key"

# ----------------------
# 1. INITIALIZE PINECONE
# ----------------------
pinecone.init(
    api_key=os.environ["PINECONE_API_KEY"],
    environment=os.environ["PINECONE_ENV"]
)
index_name = "rag-demo"

if index_name not in pinecone.list_indexes():
    pinecone.create_index(index_name, dimension=768)
index = pinecone.Index(index_name)

# ----------------------
# 2. EMBEDDINGS (HuggingFace)
# ----------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ----------------------
# 3. VECTORSTORE (Pinecone)
# ----------------------
vectorstore = Pinecone(
    index, 
    embedding_model.embed_query,
    "text"
)

# ----------------------
# 4. LOAD DOCUMENTS
# ----------------------
loader = TextLoader("docs/sample.txt")  # replace with your docs folder
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

# Add documents to Pinecone
vectorstore.add_documents(texts)

# ----------------------
# 5. SETUP GOOGLE GEN AI LLM
# ----------------------
llm = GoogleGenerativeAI(
                    model = "gemini-2.0-flash",
                    temperature = 0.3,
                    max_tokens = 300,
                    google_api_key = "your api key"

                )

# ----------------------
# 6. CREATE RAG CHAIN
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
# 7. ASK QUESTIONS
# ----------------------
def ask_question(question):
    result = rag_chain({"query": question})
    print("Answer:", result["result"])
    print("\nSources:")
    for doc in result["source_documents"]:
        print("-", doc.metadata.get("source", "Unknown"))

if __name__ == "__main__":
    while True:
        query = input("\nEnter your question: ")
        if query.lower() in ["exit", "quit"]:
            break
        ask_question(query)


