"""Client of the engine endpoint that turns search text into vectors."""

from __future__ import annotations

import httpx
from pydantic import ValidationError

from lainbow.core.protocol import TextEmbeddingIn, TextEmbeddingOut

TIMEOUT_SEC = 30.0


class TextEmbeddingUnavailableError(Exception):
    """The text engine could not be reached or refused the request."""


class TextEmbedder:
    """Embeds search text through the engine's ``/text-embedding`` endpoint."""

    def __init__(self, base_url: str) -> None:
        self._url = base_url.rstrip("/") + "/text-embedding"
        self._client = httpx.Client(timeout=TIMEOUT_SEC)

    def embed(self, model: str, text: str) -> list[float]:
        """Return the embedding of ``text`` for ``model``."""
        payload = TextEmbeddingIn(model=model, text=text).model_dump()
        try:
            response = self._client.post(self._url, json=payload)
            response.raise_for_status()
            parsed = TextEmbeddingOut.model_validate(response.json())
        except (httpx.HTTPError, ValidationError, ValueError) as e:
            raise TextEmbeddingUnavailableError(str(e)) from e
        return parsed.embedding

    def close(self) -> None:
        """Release the HTTP connections."""
        self._client.close()


__all__ = ["TextEmbedder", "TextEmbeddingUnavailableError"]
