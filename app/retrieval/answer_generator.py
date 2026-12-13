
"""Generate document-grounded answers with evidence and citation validation."""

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
    """Generate an answer only when retrieved evidence supports it."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not chunks:
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    # 1. Prepare retrieved evidence.
    evidence = []

    for index, chunk in enumerate(chunks, start=1):
        evidence.append(
            f"[CHUNK {index} | PAGE {chunk['page']}]\n"
            f"{chunk['text']}"
        )

    evidence_text = "\n\n".join(evidence)

    # 2. Require an explicit evidence-sufficiency decision.
    messages = [
        {
            "role": "system",
            "content": (
                "You are a document question-answering assistant. "
                "Use ONLY the supplied document chunks. "
                "Do not use outside knowledge or assumptions.\n\n"

                "First determine whether the supplied evidence "
                "directly supports an answer to the question.\n\n"

                "Set supported=true ONLY when the evidence contains "
                "the information needed to answer the question. "
                "A passage being related to the topic is not enough. "
                "Do not infer missing numbers, dates, names, or facts. "
                "Do not treat a mention of a subject as proof of a "
                "specific value about that subject.\n\n"

                "If the evidence is insufficient, set supported=false, "
                "use the exact answer "
                "'I don't know. I could not find this in the document.' "
                "and return an empty citations list.\n\n"

                "If supported=true, provide a concise answer and "
                "at least one exact quotation that directly supports "
                "the answer. Quotes must be copied exactly from "
                "the supplied chunks.\n\n"

                "Return valid JSON only, with this exact structure:\n"
                "{"
                '"supported": true, '
                '"answer": "Answer based only on the evidence", '
                '"citations": ['
                '{"page": 4, "quote": "Exact supporting text"}'
                "]}"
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

    # 3. Generate using the existing provider fallback.
    _, response_text = await route_completion(
        messages=messages,
        max_tokens=512,
    )

    result = extract_json(response_text)

    # 4. Require an explicit positive support decision.
    if result.get("supported") is not True:
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    answer = result.get("answer")

    if not isinstance(answer, str) or not answer.strip():
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    if "i don't know" in answer.lower():
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    # 5. Map pages actually supplied to the model.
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

        if page in cited_pages:
            continue

        cited_pages.add(page)

        verified_citations.append({
            "source": matching_chunk["document"],
            "page": page,
            "quote": quote,
        })

    # 7. Abstain if no supporting quotation can be verified.
    if not verified_citations:
        return {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    # 8. Remove model-generated page references.
    answer = re.sub(
        r"\[\s*p\.\s*\d+\s*\]",
        "",
        answer,
        flags=re.IGNORECASE,
    )

    # 9. Reconstruct page references from verified citations.
    answer = answer.strip()

    for page in sorted(cited_pages):
        answer += f" [p.{page}]"

    return {
        "answer": answer.strip(),
        "found": True,
        "citations": verified_citations,
    }
