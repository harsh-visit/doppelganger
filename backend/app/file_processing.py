import io
from dataclasses import dataclass

import pytesseract
from docx import Document
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader


MAX_FILES = 5
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_TOTAL_SIZE = 25 * 1024 * 1024
MAX_EXTRACTED_CHARS = 100_000
MAX_IMAGE_PIXELS = 40_000_000

TEXT_EXTENSIONS = {".txt", ".md", ".csv"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_TYPES | {".pdf", ".docx"}

SIGNATURES = {
    ".pdf": lambda data: data.startswith(b"%PDF-"),
    ".docx": lambda data: data.startswith(b"PK"),
    ".png": lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"),
    ".jpg": lambda data: data.startswith(b"\xff\xd8\xff"),
    ".jpeg": lambda data: data.startswith(b"\xff\xd8\xff"),
    ".webp": lambda data: (
        len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    ),
}


@dataclass
class ProcessedImage:
    filename: str
    mime_type: str
    data: bytes


@dataclass
class ProcessedAttachments:
    extracted_text: str
    images: list[ProcessedImage]


def _extract_document(filename: str, extension: str, data: bytes) -> str:
    try:
        if extension == ".pdf":
            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        elif extension == ".docx":
            document = Document(io.BytesIO(data))
            parts = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))
            text = "\n".join(parts)
        else:
            text = data.decode("utf-8-sig")

    except (UnicodeDecodeError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Could not read {filename}. Check that the file is valid.",
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract text from {filename}.",
        ) from error

    return text[:MAX_EXTRACTED_CHARS]


def _extract_image_text(filename: str, data: bytes) -> str:
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=f"{filename} has too many pixels to process safely.",
                )

            image = ImageOps.exif_transpose(source).convert("L")
            image = ImageOps.autocontrast(image)

            if image.width < 1800:
                scale = min(1800 / image.width, 3)
                image = image.resize(
                    (int(image.width * scale), int(image.height * scale))
                )

            return pytesseract.image_to_string(image, timeout=15)[
                :MAX_EXTRACTED_CHARS
            ]

    except HTTPException:
        raise
    except pytesseract.TesseractNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="Tesseract OCR is not installed or is not available on the server.",
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=422,
            detail=f"OCR could not finish processing {filename}.",
        ) from error
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"{filename} is not a valid supported image.",
        ) from error


async def process_uploads(files: list[UploadFile]) -> ProcessedAttachments:
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail="You can upload at most 5 files.")

    total_size = 0
    text_parts: list[str] = []
    images: list[ProcessedImage] = []

    for upload in files:
        filename = (upload.filename or "").strip()
        extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        if not filename or extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"{filename or 'A file'} has an unsupported file type.",
            )

        data = await upload.read(MAX_FILE_SIZE + 1)

        if len(data) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} exceeds the 10 MB per-file limit.",
            )

        total_size += len(data)
        if total_size > MAX_TOTAL_SIZE:
            raise HTTPException(
                status_code=413,
                detail="The combined upload size exceeds 25 MB.",
            )

        signature_check = SIGNATURES.get(extension)
        if signature_check is not None and not signature_check(data):
            raise HTTPException(
                status_code=415,
                detail=f"{filename} does not match its file extension.",
            )

        if extension in TEXT_EXTENSIONS or extension in {".pdf", ".docx"}:
            extracted = _extract_document(filename, extension, data)
            if extracted.strip():
                text_parts.append(f"--- Extracted from {filename} ---\n{extracted}")

        elif extension in IMAGE_TYPES:
            text = _extract_image_text(filename, data)
            if text.strip():
                text_parts.append(f"--- OCR from {filename} ---\n{text}")

            mime_type = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
            }[extension]
            images.append(ProcessedImage(filename, mime_type, data))

    return ProcessedAttachments(
        extracted_text="\n\n".join(text_parts),
        images=images,
    )
