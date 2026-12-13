
"""Bounded, time-limited caches for chat and document answers."""

import hashlib
import json

from dataclasses import dataclass

from cachetools import TTLCache

from app.config import (
    CACHE_MAX_SIZE,
    CACHE_TTL_SECONDS,
    CHAT_MAX_TOKENS,
    PROVIDERS,
)


# ============================================================
# M1 — Cached Chat Response
# ============================================================

@dataclass(frozen=True)
class CachedResponse:
    """A successfully completed chat response."""

    text: str
    provider: str
    model: str


# ============================================================
# M2 — Cached Document Answer
# ============================================================

@dataclass(frozen=True)
class CachedRAGResponse:
    """A successfully completed document-grounded answer."""

    answer: str
    found: bool
    citations: list[dict]


# ============================================================
# M1 — Chat Response Cache
# ============================================================

class ResponseCache:
    """Bounded in-memory cache for streaming chat responses."""

    def __init__(
        self,
        max_size: int = CACHE_MAX_SIZE,
        ttl_seconds: int = CACHE_TTL_SECONDS,
    ):
        self._cache = TTLCache(
            maxsize=max_size,
            ttl=ttl_seconds,
        )

    @staticmethod
    def make_key(messages: list[dict]) -> str:
        """Generate a deterministic key from chat configuration."""

        payload = {
            "version": "m1-v1",
            "messages": messages,
            "max_tokens": CHAT_MAX_TOKENS,
            "providers": [
                {
                    "name": provider.name,
                    "model": provider.model,
                }
                for provider in PROVIDERS
            ],
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get(self, key: str) -> CachedResponse | None:
        """Retrieve an existing, unexpired chat response."""

        return self._cache.get(key)

    def set(
        self,
        key: str,
        response: CachedResponse,
    ) -> None:
        """Store a completed chat response."""

        if not response.text.strip():
            return

        self._cache[key] = response

    def clear(self) -> None:
        self._cache.clear()

    def size(self) -> int:
        return len(self._cache)


# ============================================================
# M2 — Document Answer Cache
# ============================================================

class RAGResponseCache:
    """Bounded in-memory cache for document-grounded answers."""

    def __init__(
        self,
        max_size: int = CACHE_MAX_SIZE,
        ttl_seconds: int = CACHE_TTL_SECONDS,
    ):
        self._cache = TTLCache(
            maxsize=max_size,
            ttl=ttl_seconds,
        )

    @staticmethod
    def make_key(
        question: str,
        corpus_version: str,
    ) -> str:
        """
        Generate a deterministic key using the standalone question
        and corpus version.
        """

        payload = {
            "version": "m2-v1",
            "question": question.strip(),
            "corpus_version": corpus_version,
            "providers": [
                {
                    "name": provider.name,
                    "model": provider.model,
                }
                for provider in PROVIDERS
            ],
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get(self, key: str) -> CachedRAGResponse | None:
        """Retrieve an existing, unexpired document answer."""

        return self._cache.get(key)

    def set(
        self,
        key: str,
        response: CachedRAGResponse,
    ) -> None:
        """Store only complete, supported document answers."""

        if not response.found or not response.answer.strip():
            return

        if not response.citations:
            return

        self._cache[key] = response

    def clear(self) -> None:
        self._cache.clear()

    def size(self) -> int:
        return len(self._cache)


# ============================================================
# Shared Application-Level Caches
# ============================================================

response_cache = ResponseCache()

rag_response_cache = RAGResponseCache()
