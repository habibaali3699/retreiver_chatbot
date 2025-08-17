from fastapi import FastAPI
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

# ---------------- Setup ----------------
load_dotenv()
app = FastAPI()

DB_DIR = "./db_chroma"

emb_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# ---------------- API Schemas ----------------
class FolderInput(BaseModel):
    folder_path: str  

class Question(BaseModel):
    q: str

# ---------------- Build DB ----------------
@app.post("/index")
async def index_pdfs(data: FolderInput):
    try:
        # Load all PDFs in the folder
        loader = PyPDFDirectoryLoader(data.folder_path)
        docs = loader.load()

        if not docs:
            return {"status": "❌ No PDF files found in the folder."}

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=250)
        chunks = splitter.split_documents(docs)

        # Build Vector DB (no persist needed)
        vectordb = Chroma.from_documents(chunks, emb_model, persist_directory=DB_DIR)

        # Verify DB
        retriever = vectordb.as_retriever(search_kwargs={"k": 4})
        test_docs = retriever.get_relevant_documents("test")
        if not test_docs:
            return {"status": "❌ Indexing failed. No documents stored in DB."}

        return {"status": f"✅ Index created with {len(chunks)} chunks from {len(docs)} documents"}

    except Exception as e:
        return {"status": f"❌ Build failed: {e}"}

# ---------------- Retriever + QA ----------------
# Load existing DB
vectordb = Chroma(persist_directory=DB_DIR, embedding_function=emb_model)
retriever = vectordb.as_retriever(search_kwargs={"k": 4})

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.1
)

# --------- Prompt template ---------
prompt_template = ChatPromptTemplate.from_messages([
    ("system",
     "You are an assistant that answers questions based on the provided documents. "
     "Use only the available text. If the question is too broad, answer based on the documents as best as possible. "
     "Do not ask for clarification. "
     "If the answer is not available in the documents, say (Not available).\n\nText:\n{context}"),
    ("human", "{question}")
])

doc_chain = create_stuff_documents_chain(llm, prompt_template)

qa = RetrievalQA.from_chain_type(
    llm=llm, retriever=retriever, chain_type="stuff", return_source_documents=True
)

# ---------------- Ask ----------------
@app.post("/query")
async def query(data: Question):
    try:
        docs = retriever.get_relevant_documents(data.q)
        if not docs:
            return {"answer": "❌ No documents found. Please index PDFs first."}

        ans = qa.invoke({"query": data.q})
        return {"answer": ans["result"]}

    except Exception as e:
        return {"answer": f"❌ Query failed: {e}"}
