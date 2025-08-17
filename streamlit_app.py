import streamlit as st
import requests
import os

API_URL = "http://127.0.0.1:8000"  # رابط الـ FastAPI

st.title("📚 PDF Chatbot with RAG")

# ---------------- Upload Section ----------------
st.header("📤 Upload PDF(s)")
uploaded_files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)

if uploaded_files and st.button("Build Vector DB"):
    os.makedirs("temp_pdfs", exist_ok=True)

    for file in uploaded_files:
        with open(os.path.join("temp_pdfs", file.name), "wb") as f:
            f.write(file.getvalue())

    # استدعاء endpoint /index في FastAPI
    response = requests.post(f"{API_URL}/index", json={"folder_path": "temp_pdfs"})
    if response.status_code == 200:
        st.success(response.json().get("status", "✅ Index created"))
    else:
        st.error(f"❌ Build failed: {response.text}")

# ---------------- Ask Section ----------------
st.header("🔍 Ask a Question")
query = st.text_input("Enter your question:")

if st.button("Ask") and query:
    # استدعاء endpoint /query في FastAPI
    response = requests.post(f"{API_URL}/query", json={"q": query})
    if response.status_code == 200:
        answer = response.json().get("answer", "No answer found.")
        st.write("### 🤖 Answer:")
        st.success(answer)
    else:
        st.error(f"❌ Failed: {response.text}")
