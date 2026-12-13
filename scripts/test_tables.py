
import pymupdf
import pdfplumber

PDF_PATH = "data/source.pdf"

print("=" * 55)
print("TABLE EXTRACTION COMPARISON")
print("=" * 55)

# Method 1: pdfplumber
print("\n[PDFPLUMBER]")

with pdfplumber.open(PDF_PATH) as pdf:
    page = pdf.pages[2]
    tables = page.extract_tables()

    for index, table in enumerate(tables, start=1):
        print(f"\nTable {index}:")
        for row in table:
            print(row)

# Method 2: PyMuPDF
print("\n[PYMUPDF]")

doc = pymupdf.open(PDF_PATH)
page = doc[2]

if hasattr(page, "find_tables"):
    result = page.find_tables()

    for index, table in enumerate(result.tables, start=1):
        print(f"\nTable {index}:")
        for row in table.extract():
            print(row)
else:
    print("Table detection is unavailable in this PyMuPDF version.")

print("\nComparison completed.")
