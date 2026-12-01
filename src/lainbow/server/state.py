"""Typed application state and FastAPI dependencies for the Lainbow server."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session, sessionmaker

from lainbow.core.settings import ServerSettings
from lainbow.db.work import Task
from lainbow.server.runs import RunExecutor
from lainbow.server.text_embedding import TextEmbedder


@dataclass(frozen=True)
class ServerState:
    """Runtime dependencies initialized during server lifespan."""

    settings: ServerSettings
    session_factory: sessionmaker[Session]
    active_tasks: tuple[Task, ...]
    text_embedder: TextEmbedder
    executor: RunExecutor


def get_state(request: Request) -> ServerState:
    """Return the initialized ``ServerState`` from ``request.app.state``."""
    state = getattr(request.app.state, "server", None)
    if not isinstance(state, ServerState):
        raise RuntimeError("server state is not initialized")
    return state


StateDep = Annotated[ServerState, Depends(get_state)]


def get_session(state: StateDep) -> Iterator[Session]:
    """Yield a database session for the request."""
    with state.session_factory() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]

__all__ = ["ServerState", "SessionDep", "StateDep", "get_session", "get_state"]
