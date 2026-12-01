"""Tiny HTTP endpoint that embeds text queries for the server."""

import logging
import threading

import uvicorn
from fastapi import FastAPI, HTTPException

from lainbow.core.protocol import TextEmbeddingIn, TextEmbeddingOut
from lainbow.engine.pool import ModelPool

logger = logging.getLogger(__name__)


def create_app(pool: ModelPool) -> FastAPI:
    """Build the app serving every text-capable model in ``pool``."""
    app = FastAPI(title="Lainbow engine text endpoint")

    @app.post("/text-embedding")
    def text_embedding(body: TextEmbeddingIn) -> TextEmbeddingOut:
        if not pool.has_text_model(body.model):
            raise HTTPException(status_code=404, detail=f"unknown text model {body.model!r}")
        return TextEmbeddingOut(
            embedding=[float(x) for x in pool.embed_text(body.model, body.text)]
        )

    return app


def serve_in_thread(app: FastAPI, port: int) -> threading.Thread:
    """Run the app with uvicorn in a daemon thread."""
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="text-api", daemon=True)
    thread.start()
    logger.info("text-embedding endpoint listening on port %d", port)
    return thread
