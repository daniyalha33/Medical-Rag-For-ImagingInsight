import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from services.ingestion import ingest_pdf, delete_document
from database import get_supabase

router = APIRouter()


class IngestResponse(BaseModel):
    filename: str
    chunks_stored: int
    message: str


class DeleteResponse(BaseModel):
    filename: str
    chunks_deleted: int


class DocumentInfo(BaseModel):
    filename: str
    chunk_count: int


@router.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF and ingest it into the knowledge base.
    Accepts only PDF files.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save to a temp file (pymupdf4llm needs a file path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        chunks_stored = await ingest_pdf(tmp_path, file.filename)
    finally:
        pass

    return IngestResponse(
        filename=file.filename,
        chunks_stored=chunks_stored,
        message=f"Successfully ingested {chunks_stored} chunks from '{file.filename}'.",
    )


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """List all documents currently in the knowledge base."""
    supabase = get_supabase()
    result = supabase.table("documents").select("filename").execute()

    # Count chunks per filename
    counts: dict[str, int] = {}
    for row in result.data:
        counts[row["filename"]] = counts.get(row["filename"], 0) + 1

    return [
        DocumentInfo(filename=fn, chunk_count=cnt) for fn, cnt in counts.items()
    ]


@router.delete("/documents/{filename}", response_model=DeleteResponse)
async def remove_document(filename: str):
    """Remove a document and all its chunks from the knowledge base."""
    deleted = await delete_document(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document found with filename '{filename}'.")
    return DeleteResponse(filename=filename, chunks_deleted=deleted)