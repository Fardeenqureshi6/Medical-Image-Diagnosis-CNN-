import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Legal RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "message": "Legal RAG API is running"}


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    """Accept uploaded legal documents and save them to disk."""
    try:
        upload_dir = os.getenv("UPLOAD_DIR", "./data/uploads")
        os.makedirs(upload_dir, exist_ok=True)

        saved_files = []
        for file in files:
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF files are supported")

            file_path = os.path.join(upload_dir, file.filename)
            with open(file_path, "wb") as f:
                f.write(await file.read())
            saved_files.append(file_path)

        return {"status": "success", "files": saved_files}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
