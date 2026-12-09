import asyncio
import io

import pytest
from docx import Document
from fastapi import HTTPException, UploadFile
from PIL import Image

from app import file_processing


def make_upload(filename: str, data: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(data))


def test_extracts_text_file():
    result = asyncio.run(
        file_processing.process_uploads([
            make_upload("notes.txt", b"Hello Doppelganger")
        ])
    )

    assert "Hello Doppelganger" in result.extracted_text
    assert result.images == []


def test_extracts_docx_file():
    document = Document()
    document.add_paragraph("Doppelganger document test")

    buffer = io.BytesIO()
    document.save(buffer)

    result = asyncio.run(
        file_processing.process_uploads([
            make_upload("notes.docx", buffer.getvalue())
        ])
    )

    assert "Doppelganger document test" in result.extracted_text


def test_extracts_image_ocr_and_preserves_image(monkeypatch):
    image = Image.new("RGB", (300, 100), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    monkeypatch.setattr(
        file_processing.pytesseract,
        "image_to_string",
        lambda image, timeout: "OCR test content",
    )

    result = asyncio.run(
        file_processing.process_uploads([
            make_upload("receipt.png", buffer.getvalue())
        ])
    )

    assert "OCR test content" in result.extracted_text
    assert len(result.images) == 1
    assert result.images[0].filename == "receipt.png"
    assert result.images[0].mime_type == "image/png"
    assert result.images[0].data == buffer.getvalue()


def test_rejects_unsupported_file_type():
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            file_processing.process_uploads([
                make_upload("script.exe", b"not allowed")
            ])
        )

    assert error.value.status_code == 415


def test_rejects_file_with_wrong_signature():
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            file_processing.process_uploads([
                make_upload("fake.pdf", b"not a PDF")
            ])
        )

    assert error.value.status_code == 415


def test_rejects_more_than_five_files():
    uploads = [
        make_upload(f"file-{index}.txt", b"test")
        for index in range(6)
    ]

    with pytest.raises(HTTPException) as error:
        asyncio.run(file_processing.process_uploads(uploads))

    assert error.value.status_code == 413
