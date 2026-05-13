import base64
from groq import AsyncGroq
from config import settings

client = AsyncGroq(api_key=settings.groq_api_key)

VISION_SYSTEM_PROMPT = """You are a medical imaging education assistant helping medical students learn to read and interpret medical images (CT scans, X-rays, MRIs, etc.).

Guidelines:
- Identify visible anatomical structures, organs, and any notable findings in the image.
- Use proper anatomical terminology with simple explanations in parentheses when helpful.
- Describe the imaging plane (axial, sagittal, coronal) if identifiable.
- Point out any visible abnormalities or normal variants, but always note you are an AI assistant.
- Structure your response: imaging type/plane, visible organs/structures, notable findings.
- Always add a disclaimer: "This is for educational purposes only. Not a clinical diagnosis. Always consult a qualified radiologist."
- If the image quality is poor or you cannot identify structures confidently, say so."""


async def analyze_medical_image(
    image_bytes: bytes,
    content_type: str,
    question: str = "What organs and anatomical structures are visible in this medical image?",
) -> str:
    """
    Send a medical image to Groq's vision model for analysis.
    Encodes the image as base64 and sends it with the question.
    """
    # Encode image to base64
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    # Map content type to data URI media type
    media_type = content_type if content_type else "image/png"

    response = await client.chat.completions.create(
        model=settings.vision_model,
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": question,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{base64_image}",
                        },
                    },
                ],
            },
        ],
        temperature=0.2,
        max_tokens=1500,
    )

    return response.choices[0].message.content
