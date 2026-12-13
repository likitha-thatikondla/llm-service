
"""Rewrite follow-up questions using conversation history."""

from app.router import route_completion


async def rewrite_question(
    question: str,
    history: list[dict] | None = None,
) -> str:
    """
    Convert a follow-up question into a standalone question.

    If there is no conversation history, return the original question.
    """

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not history:
        return question

    # Retain the most recent conversation turns.
    recent_history = history[-6:]

    conversation = []

    for message in recent_history:
        role = message.get("role")
        content = message.get("content", "")

        if role not in {"user", "assistant"}:
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        conversation.append(
            f"{role.upper()}: {content.strip()}"
        )

    if not conversation:
        return question

    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's latest question as a standalone "
                "question using the conversation history. "
                "Resolve references such as it, they, this, and that. "
                "Preserve the original intent. "
                "Do not answer the question. "
                "Do not add information that is not in the history. "
                "Return only the rewritten question."
            ),
        },
        {
            "role": "user",
            "content": (
                "Conversation history:\n"
                + "\n".join(conversation)
                + "\n\nLatest question:\n"
                + question
            ),
        },
    ]

    _, rewritten = await route_completion(
        messages=messages,
        max_tokens=128,
    )

    rewritten = rewritten.strip().strip('"').strip()

    if not rewritten:
        raise ValueError("Question rewriting returned empty text.")

    return rewritten
