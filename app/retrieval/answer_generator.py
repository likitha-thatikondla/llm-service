
"""Generate document-grounded answers with validated citations."""

import json
import re

from app.router import route_completion


UNKNOWN_ANSWER = "I don't know. I could not find this in the document."


def normalize_text(text: str) -> str:
    """Normalize whitespace for quotation validation."""
    return " ".join(text.split())


def extract_json(response: str) -> dict:
    """Parse JSON returned by the answer model."""

    response = response.strip()

    # Handle optional Markdown code fences.
    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response,
        flags=re.IGNORECASE,
    )

    try:
        result = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Answer model returned invalid JSON."
        ) from exc

    if not isinstance(result, dict):
        raise ValueError("Answer response must be a JSON object.")

    return result


async def generate_answer(
    question: str,
    chunks: list[dict],
) -> dict:
    """Generate an answer using only retrieved document evidence."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not chunks:
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    # 1. Prepare the retrieved evidence.
    evidence = []

    for index, chunk in enumerate(chunks, start=1):
        evidence.append(
            f"[CHUNK {index} | PAGE {chunk['page']}]\n"
            f"{chunk['text']}"
        )

    evidence_text = "\n\n".join(evidence)

    # 2. Prepare instructions for the answer model.
    messages = [
        {
            "role": "system",
            "content": (
                "You are a document question-answering assistant. "
                "Answer ONLY using the supplied document chunks. "
                "Do not use outside knowledge. "
                "If the evidence does not answer the question, "
                "return 'I don't know'. "
                "Cite supporting pages in the answer using [p.N]. "
                "Return valid JSON only, with this exact structure:\n"
                "{"
                '"answer": "Your answer with page citations", '
                '"citations": ['
                '{"page": 4, "quote": "Exact supporting text from a chunk"}'
                "]}"
                "\nEach quote must be copied exactly from a supplied chunk. "
                "Do not invent page numbers or quotations."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Retrieved document chunks:\n{evidence_text}"
            ),
        },
    ]

    # 3. Generate an answer using the existing provider fallback.
    _, response_text = await route_completion(
        messages=messages,
        max_tokens=512,
    )

    result = extract_json(response_text)

    answer = result.get("answer")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer model returned an empty answer.")

    # 4. Handle questions the model cannot answer.
    if "i don't know" in answer.lower():
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    # 5. Build a mapping of pages actually supplied to the model.
    supplied_pages = {}

    for chunk in chunks:
        page = chunk["page"]
        supplied_pages.setdefault(page, []).append(chunk)

    # 6. Validate model-generated citations.
    verified_citations = []
    cited_pages = set()

    model_citations = result.get("citations", [])

    if not isinstance(model_citations, list):
        model_citations = []

    for citation in model_citations:
        if not isinstance(citation, dict):
            continue

        page = citation.get("page")
        quote = citation.get("quote")

        if not isinstance(page, int) or not isinstance(quote, str):
            continue

        if page not in supplied_pages or not quote.strip():
            continue

        normalized_quote = normalize_text(quote)

        matching_chunk = next(
            (
                chunk
                for chunk in supplied_pages[page]
                if normalized_quote in normalize_text(chunk["text"])
            ),
            None,
        )

        if matching_chunk is None:
            continue

        # Avoid duplicate citations for the same page.
        if page in cited_pages:
            continue

        cited_pages.add(page)

        # Construct citation metadata from retrieved evidence.
        verified_citations.append({
            "source": matching_chunk["document"],
            "page": page,
            "quote": quote,
        })

    # 7. Abstain if no citation could be verified.
    if not verified_citations:
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    # 8. Remove all model-generated page references.
    # This also handles spacing variations such as [p. 4].
    answer = re.sub(
        r"\[\s*p\.\s*\d+\s*\]",
        "",
        answer,
        flags=re.IGNORECASE,
    )

    # 9. Reconstruct page references using verified citations only.
    answer = answer.strip()

    for page in sorted(cited_pages):
        answer += f" [p.{page}]"

    return {
        "answer": answer.strip(),
        "found": True,
        "citations": verified_citations,
    }
