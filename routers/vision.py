from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from pydantic import BaseModel
from services.vision import analyze_medical_image

router = APIRouter()

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
MAX_SIZE_MB = 20


class VisionResponse(BaseModel):
    analysis: str
    question: str
    model: str
    disclaimer: str = "This is for educational purposes only. Not a clinical diagnosis. Always consult a qualified radiologist."


@router.post("/vision/analyze", response_model=VisionResponse)
async def analyze_image(
    file: UploadFile = File(..., description="Medical image (CT, X-ray, MRI) — JPEG, PNG, or WebP"),
    question: str = Form(
        default="What organs and anatomical structures are visible in this medical image? Describe any notable findings.",
        description="Question to ask about the image",
    ),
):
    """
    Upload a medical image (CT scan slice, X-ray, MRI) and get an AI analysis.
    The vision model will identify organs, structures, and notable findings.
    """
    # Validate file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {', '.join(ALLOWED_TYPES)}",
        )

    # Read image bytes
    image_bytes = await file.read()

    # Validate file size
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > MAX_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({size_mb:.1f} MB). Maximum allowed: {MAX_SIZE_MB} MB.",
        )

    try:
        analysis = await analyze_medical_image(
            image_bytes=image_bytes,
            content_type=file.content_type,
            question=question,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Vision model error: {str(e)}",
        )

    from config import settings

    return VisionResponse(
        analysis=analysis,
        question=question,
        model=settings.vision_model,
    )
