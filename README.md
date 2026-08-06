<<<<<<< HEAD
# Legal RAG System

This project implements a production-ready Retrieval-Augmented Generation (RAG) system for legal document question answering using FastAPI, Streamlit, OpenAI, FAISS, and LangChain.

## Project Structure

- app/: FastAPI application entry points
- data/: uploaded documents and processed text
- vector_db/: FAISS index and metadata
- rag/: modular RAG components
- utils/: utility helpers
- main.py: backend entry point
- requirements.txt: dependencies

## Setup

1. Create a virtual environment using Python 3.11 or 3.10.
2. Install dependencies:
   pip install -r requirements.txt
3. Copy .env.example to .env and fill in your values.

> Python 3.14 is not a good fit for this dependency set because several packages require a compatible compiler toolchain. Using Python 3.11 or 3.10 avoids the install errors.
4. Run the backend:
   uvicorn main:app --reload
5. Run the frontend:
   streamlit run app/streamlit_app.py

## Notes

- The system answers only from uploaded legal documents.
- If the retrieved context is insufficient, it returns a fallback message.
- Source documents, page numbers, and similarity scores are displayed.
=======
# Legal RAG System

This project implements a production-ready Retrieval-Augmented Generation (RAG) system for legal document question answering using FastAPI, Streamlit, OpenAI, FAISS, and LangChain.

## Project Structure

- app/: FastAPI application entry points
- data/: uploaded documents and processed text
- vector_db/: FAISS index and metadata
- rag/: modular RAG components
- utils/: utility helpers
- main.py: backend entry point
- requirements.txt: dependencies

## Setup

1. Create a virtual environment using Python 3.11 or 3.10.
2. Install dependencies:
   pip install -r requirements.txt
3. Copy .env.example to .env and fill in your values.

> Python 3.14 is not a good fit for this dependency set because several packages require a compatible compiler toolchain. Using Python 3.11 or 3.10 avoids the install errors.
4. Run the backend:
   uvicorn main:app --reload
5. Run the frontend:
   streamlit run app/streamlit_app.py

## Notes

- The system answers only from uploaded legal documents.
- If the retrieved context is insufficient, it returns a fallback message.
- Source documents, page numbers, and similarity scores are displayed.
>>>>>>> 9d3000755478334bd61e7d0cfb4caa1d9d546972
