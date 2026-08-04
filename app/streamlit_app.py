import os
import glob
import streamlit as st
from dotenv import load_dotenv
from utils.pipeline import LegalRAGPipeline

load_dotenv()

st.set_page_config(page_title="Legal Document QA", page_icon="⚖️", layout="wide")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = LegalRAGPipeline()

st.title("Legal Document Question Answering")
st.caption("Ask questions based only on your uploaded legal documents")

with st.sidebar:
    st.header("Upload Legal Documents")
    uploaded_files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Process Documents") and uploaded_files:
        saved_paths = []
        upload_dir = os.getenv("UPLOAD_DIR", "./data/uploads")
        os.makedirs(upload_dir, exist_ok=True)
        for uploaded_file in uploaded_files:
            path = os.path.join(upload_dir, uploaded_file.name)
            with open(path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            saved_paths.append(path)

        with st.spinner("Processing documents..."):
            st.session_state.pipeline.ingest_documents(saved_paths)
        st.success("Documents processed successfully")

    st.subheader("Available Documents")
    uploaded_docs = glob.glob(os.path.join(os.getenv("UPLOAD_DIR", "./data/uploads"), "*.pdf"))
    if uploaded_docs:
        for doc in uploaded_docs:
            st.write(os.path.basename(doc))
    else:
        st.write("No documents uploaded yet")

question = st.text_area("Ask a question about the legal documents")
if st.button("Get Answer") and question.strip():
    with st.spinner("Searching the legal documents..."):
        result = st.session_state.pipeline.answer_question(question)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    for source in result["sources"]:
        st.write(f"- Document: {source['source']} | Page: {source['page_number']} | Similarity: {source['similarity_score']}")
        st.caption(source["text"][:500] + "...")
