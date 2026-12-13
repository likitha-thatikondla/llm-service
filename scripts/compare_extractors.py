
import pymupdf
import pdfplumber

PDF_PATH = "data/source.pdf"

print("=" * 55)
print("PDF EXTRACTION COMPARISON")
print("=" * 55)

# PyMuPDF inspection
print("\n[PyMuPDF]")
doc = pymupdf.open(PDF_PATH)

for page_number, page in enumerate(doc, start=1):
    text = page.get_text().strip()
    images = len(page.get_images())

    print(
        f"Page {page_number}: "
        f"{len(text.split())} words | "
        f"{len(text)} characters | "
        f"{images} images"
    )

# pdfplumber inspection
print("\n[pdfplumber]")

with pdfplumber.open(PDF_PATH) as pdf:
    for page_number, page in enumerate(pdf.pages, start=1):
        text = page.extract_text() or ""
        tables = page.extract_tables()

        print(
            f"Page {page_number}: "
            f"{len(text.split())} words | "
            f"{len(tables)} tables detected"
        )

print("\nComparison completed.")
