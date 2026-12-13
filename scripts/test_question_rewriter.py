
import asyncio

from app.retrieval.question_rewriter import rewrite_question


async def main():
    # Test 1: No history — original question should be preserved.
    original = "What is the primary objective?"

    result = await rewrite_question(original)

    print("Test 1 — No history")
    print("Input:", original)
    print("Output:", result)
    assert result == original

    # Test 2: Follow-up — should become standalone.
    history = [
        {
            "role": "user",
            "content": "What did the pilot evaluate?"
        },
        {
            "role": "assistant",
            "content": (
                "It evaluated a document search assistant "
                "using technical course notes."
            )
        }
    ]

    follow_up = "Why was it useful?"

    result = await rewrite_question(
        follow_up,
        history,
    )

    print("\nTest 2 — Follow-up")
    print("Input:", follow_up)
    print("Rewritten:", result)


if __name__ == "__main__":
    asyncio.run(main())
