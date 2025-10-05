import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq  # use Groq LLM
import os

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="PDF Query System (Groq + LangChain)", layout="wide")
st.title("📄 PDF Query System using LangChain + Groq")

# Sidebar for PDF Upload
st.sidebar.header("Upload PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf")

# Sidebar for API key input (optional if using .env)
groq_api_key = st.sidebar.text_input("🔑 Enter your Groq API key", type="password")
if not groq_api_key:
    groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if uploaded_file is not None:
    with open("uploaded.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success("✅ PDF uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader("uploaded.pdf")
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Vector Store
    st.session_state.vectorstore = FAISS.from_documents(docs, embeddings)
    st.info("🔍 PDF processed and indexed. You can now ask questions!")

# Question Input
question = st.text_input("💬 Ask a question from the PDF:")

if question and st.session_state.vectorstore:
    if not groq_api_key:
        st.warning("Please enter your Groq API key in the sidebar or .env file.")
    else:
        retriever = st.session_state.vectorstore.as_retriever()
        llm = ChatGroq(groq_api_key=groq_api_key, model_name="mixtral-8x7b")  #  Groq model
        qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
        
        with st.spinner("Thinking..."):
            answer = qa.run(question)
        
        st.subheader("📌 Answer")
        st.write(answer)
