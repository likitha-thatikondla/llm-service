
"""Page-aware PDF extraction for document ingestion."""

from io import BytesIO
from pathlib import Path

import pdfplumber
import pymupdf
import pytesseract
from PIL import Image


SCANNED_PAGE_WORD_THRESHOLD = 20
OCR_DPI = 250


def format_table(table: list[list]) -> str:
    """Convert an extracted table into readable Markdown."""

    rows = [
        [str(cell or "").strip().replace("\n", " ") for cell in row]
        for row in table
    ]

    if not rows:
        return ""

    header = rows[0]
    separator = ["---"] * len(header)

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]

    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def extract_tables(page) -> list[str]:
    """Extract tables while preserving each table as one block."""

    extracted = page.extract_tables() or []

    return [
        formatted
        for table in extracted
        if (formatted := format_table(table))
    ]


def extract_ocr(page) -> str:
    """Render a PDF page and extract its text using Tesseract."""

    pixmap = page.get_pixmap(dpi=OCR_DPI)

    image = Image.open(
        BytesIO(pixmap.tobytes("png"))
    )

    return pytesseract.image_to_string(
        image,
        lang="eng",
    ).strip()


def validate_title(title: str) -> bool:
    """Return True when the page title needs human review."""

    cleaned = title.strip()

    if not cleaned:
        return True

    if cleaned.isdigit():
        return True

    letter_count = sum(char.isalpha() for char in cleaned)

    return letter_count < 3


def parse_pdf(pdf_path: str | Path) -> list[dict]:
    """Extract text, tables, and scanned pages from a PDF."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    results = []

    with pdfplumber.open(pdf_path) as plumber_doc:
        pymupdf_doc = pymupdf.open(pdf_path)

        try:
            for index, page in enumerate(pymupdf_doc):
                page_number = index + 1

                extracted_text = page.get_text().strip()
                word_count = len(extracted_text.split())

                table_blocks = extract_tables(
                    plumber_doc.pages[index]
                )

                if word_count < SCANNED_PAGE_WORD_THRESHOLD and not table_blocks:
                    page_type = "scanned"
                    text = extract_ocr(page)

                elif table_blocks:
                    page_type = "table"
                    text = extracted_text

                    for table in table_blocks:
                        text += "\n\n" + table

                else:
                    page_type = "text"
                    text = extracted_text

                # Use the first meaningful line as the page title.
                lines = [
                    line.strip()
                    for line in text.splitlines()
                    if line.strip()
                ]

                title = lines[0] if lines else ""

                results.append({
                    "page": page_number,
                    "page_type": page_type,
                    "title": title,
                    "text": text.strip(),
                    "word_count": len(text.split()),
                    "needs_person_review": validate_title(title),
                })

        finally:
            pymupdf_doc.close()

    return results
