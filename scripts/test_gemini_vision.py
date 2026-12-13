
import asyncio
import base64

import pymupdf

from app.config import PROVIDERS
from app.providers import create_client


PDF_PATH = "data/source.pdf"


async def main():
    # Select Gemini from the existing provider configuration.
    gemini = next(
        provider for provider in PROVIDERS
        if provider.name == "gemini"
    )

    # Render scanned page 4 as PNG.
    doc = pymupdf.open(PDF_PATH)
    page = doc[3]
    pix = page.get_pixmap(dpi=200)

    image_base64 = base64.b64encode(
        pix.tobytes("png")
    ).decode("utf-8")

    # Send text + image to Gemini.
    async with create_client(gemini) as client:
        response = await client.chat.completions.create(
            model=gemini.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Extract all readable text from this "
                                "scanned document page. Preserve its "
                                "headings, paragraphs and dates. "
                                "Return only the extracted text."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    "data:image/png;base64,"
                                    + image_base64
                                )
                            },
                        },
                    ],
                }
            ],
            max_tokens=1500,
        )

    print("=" * 55)
    print("GEMINI VISION — PAGE 4")
    print("=" * 55)
    print(response.choices[0].message.content)


if __name__ == "__main__":
    asyncio.run(main())
