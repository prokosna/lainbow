"""Unit tests for the server-side text embedding client."""

from __future__ import annotations

import json

import httpx
import pytest

from lainbow.server.text_embedding import TextEmbedder, TextEmbeddingUnavailableError


def _embedder_with_response(status_code: int, body: object) -> TextEmbedder:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/text-embedding"
        assert json.loads(request.content) == {"model": "muq_mulan", "text": "chill"}
        return httpx.Response(status_code, json=body)

    embedder = TextEmbedder("http://engine.local:8001")
    embedder._client = httpx.Client(transport=httpx.MockTransport(handler))
    return embedder


def test_embed_valid_response() -> None:
    embedder = _embedder_with_response(200, {"embedding": [0.1, 0.2, 3]})
    try:
        assert embedder.embed("muq_mulan", "chill") == [0.1, 0.2, 3.0]
    finally:
        embedder.close()


@pytest.mark.parametrize(
    "bad_body",
    [
        {"embedding": ["not-a-float", 0.2]},
        {"embedding": "not-a-list"},
        {"wrong_key": [0.1, 0.2]},
        {},
    ],
)
def test_embed_invalid_response_raises_unavailable(bad_body: object) -> None:
    embedder = _embedder_with_response(200, bad_body)
    try:
        with pytest.raises(TextEmbeddingUnavailableError):
            embedder.embed("muq_mulan", "chill")
    finally:
        embedder.close()


def test_embed_http_error_raises_unavailable() -> None:
    embedder = _embedder_with_response(503, {"detail": "unavailable"})
    try:
        with pytest.raises(TextEmbeddingUnavailableError):
            embedder.embed("muq_mulan", "chill")
    finally:
        embedder.close()
