"""Validation utilities for uploaded MRI image files."""

import io
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.config import ALLOWED_EXTENSIONS, ALLOWED_PIL_FORMATS, MAX_UPLOAD_BYTES


async def validate_and_read_image(file: UploadFile) -> Tuple[str, bytes, Image.Image]:
    """Validate extension, size, and actual image decoding via Pillow.

    Rejects spoofed extensions, empty files, oversized payloads, and
    corrupted/unreadable image streams.
    """
    filename = Path(file.filename or "upload.png").name
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file extension '{ext or 'none'}'. "
                "Upload a JPEG (.jpg, .jpeg) or PNG (.png) MRI image."
            ),
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        # Verify integrity first without loading full pixel buffer
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid readable JPEG or PNG image.",
        ) from exc

    if img_format not in ALLOWED_PIL_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Decoded image format '{img_format or 'unknown'}' is not supported. "
                "Please provide a genuine JPEG or PNG image."
            ),
        )

    # Re-open cleanly to decode RGB pixels for downstream OpenCV processing
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Failed to decode image pixel data.",
        ) from exc

    if image.width < 32 or image.height < 32:
        raise HTTPException(
            status_code=400,
            detail="Image dimensions are too small (minimum 32 × 32 pixels).",
        )

    return filename, raw_bytes, image
