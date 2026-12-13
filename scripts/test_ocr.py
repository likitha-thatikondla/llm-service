
import pymupdf
import pytesseract
from PIL import Image
import io

PDF_PATH = "data/source.pdf"

# Open PDF and retrieve page 4
doc = pymupdf.open(PDF_PATH)
page = doc[3]

# Render page as an image
pix = page.get_pixmap(dpi=250)

image = Image.open(
    io.BytesIO(pix.tobytes("png"))
)

# Extract text using Tesseract
text = pytesseract.image_to_string(
    image,
    lang="eng"
)

print("=" * 50)
print("TESSERACT OCR RESULT — PAGE 4")
print("=" * 50)
print(text)
