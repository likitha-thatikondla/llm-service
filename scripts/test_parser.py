
from app.ingestion.parser import parse_pdf


pages = parse_pdf("data/source.pdf")

for page in pages:
    print("\n" + "=" * 55)
    print(f"PAGE: {page['page']}")
    print(f"TYPE: {page['page_type']}")
    print(f"TITLE: {page['title']}")
    print(f"WORDS: {page['word_count']}")
    print(f"NEEDS HUMAN REVIEW: {page['needs_person_review']}")
    print("-" * 55)
    print(page["text"][:700])
