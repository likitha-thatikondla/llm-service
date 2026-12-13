
"""Document-aware chunking with overlap and table preservation."""

import re
from pathlib import Path


CHUNK_SIZE = 120
CHUNK_OVERLAP = 30


def split_text(text: str) -> list[str]:
    """Split ordinary text into overlapping word-based chunks."""

    words = text.split()

    if not words:
        return []

    if len(words) <= CHUNK_SIZE:
        return [text.strip()]

    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):
        chunk_words = words[start:start + CHUNK_SIZE]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if start + CHUNK_SIZE >= len(words):
            break

    return chunks


def is_table_block(block: str) -> bool:
    """Identify Markdown table blocks."""

    lines = [
        line.strip()
        for line in block.splitlines()
        if line.strip()
    ]

    return (
        len(lines) >= 2
        and all(line.startswith("|") for line in lines)
    )


def chunk_pages(
    pages: list[dict],
    document_name: str,
) -> list[dict]:
    """Create searchable chunks while preserving complete tables."""

    all_chunks = []

    for page in pages:
        page_number = page["page"]
        page_type = page["page_type"]
        title = page["title"]

        text = page["text"].strip()

        # Separate Markdown tables from ordinary text.
        blocks = re.split(r"\n\s*\n", text)

        normal_text = []
        page_chunks = []

        def flush_normal_text():
            if not normal_text:
                return

            combined = "\n\n".join(normal_text)

            for part in split_text(combined):
                page_chunks.append({
                    "text": part,
                    "is_table": False,
                })

            normal_text.clear()

        for block in blocks:
            block = block.strip()

            if not block:
                continue

            if is_table_block(block):
                flush_normal_text()

                # Tables are always stored as one chunk.
                page_chunks.append({
                    "text": block,
                    "is_table": True,
                })
            else:
                normal_text.append(block)

        flush_normal_text()

        for item in page_chunks:
            content = item["text"]

            header = (
                f"Document: {document_name}\n"
                f"Section: {title}\n"
                f"Page: {page_number}"
            )

            all_chunks.append({
                "chunk_id": len(all_chunks),
                "document": document_name,
                "section": title,
                "page": page_number,
                "page_type": page_type,
                "is_table": item["is_table"],
                "needs_person_review": page["needs_person_review"],
                "text": content,
                "content": f"{header}\n\n{content}",
                "word_count": len(content.split()),
            })

    return all_chunks


def build_chunks(pdf_path: str | Path) -> list[dict]:
    """Parse a PDF and generate its searchable chunks."""

    from app.ingestion.parser import parse_pdf

    pdf_path = Path(pdf_path)

    pages = parse_pdf(pdf_path)

    return chunk_pages(
        pages=pages,
        document_name=pdf_path.name,
    )
