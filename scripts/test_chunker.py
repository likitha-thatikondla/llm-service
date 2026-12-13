
from app.ingestion.chunker import build_chunks

chunks = build_chunks("data/source.pdf")

print("=" * 60)
print("CHUNKING RESULTS")
print("=" * 60)

for chunk in chunks:
    print(f"\nChunk ID: {chunk['chunk_id']}")
    print(f"Page: {chunk['page']}")
    print(f"Type: {chunk['page_type']}")
    print(f"Table: {chunk['is_table']}")
    print(f"Words: {chunk['word_count']}")
    print(f"Section: {chunk['section']}")
    print("-" * 40)
    print(chunk["content"][:400])

print("\nTotal chunks:", len(chunks))

# Verify table preservation.
table_chunks = [
    chunk for chunk in chunks
    if chunk["is_table"]
]

print("Table chunks:", len(table_chunks))
print(
    "All tables preserved:",
    all("| Metric |" in chunk["text"] for chunk in table_chunks)
)
