"""Public song endpoints used by Sola MPD: similar songs, text search and analysis."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from lainbow.core import models
from lainbow.core.models import Purpose
from lainbow.db.search import Hit, nearest, track_by_path, vector_of
from lainbow.db.tracks import track_analyses
from lainbow.db.work import Task
from lainbow.server.state import ServerState, SessionDep, StateDep
from lainbow.server.text_embedding import TextEmbeddingUnavailableError

router = APIRouter(prefix="/api/v1/songs")

Limit = Annotated[int, Query(ge=1, le=200)]


class SongOut(BaseModel):
    """A song in a search result."""

    file_path: str
    title: str | None
    artist: str | None
    album: str | None
    genre: str | None
    score: float


class SongsOut(BaseModel):
    """Search result."""

    songs: list[SongOut]


def _songs(hits: list[Hit]) -> SongsOut:
    return SongsOut(
        songs=[
            SongOut(
                file_path=h.path,
                title=h.title,
                artist=h.artist,
                album=h.album,
                genre=h.genre,
                score=h.score,
            )
            for h in hits
        ]
    )


def active_task(state: ServerState, model: str, purpose: Purpose) -> Task:
    """Return the active task of ``model``; raise 422 if it is inactive or lacks ``purpose``."""
    spec = models.MODELS.get(model)
    if spec is None:
        raise HTTPException(status_code=422, detail=f"unknown model {model!r}")
    if purpose not in spec.purposes:
        raise HTTPException(
            status_code=422, detail=f"model {model!r} does not support {purpose.value} search"
        )
    for task in state.active_tasks:
        if task.model == model:
            return task
    raise HTTPException(status_code=422, detail=f"model {model!r} is not active on this server")


@router.get("/search")
def search_songs(
    state: StateDep,
    q: Annotated[str, Query(min_length=1)],
    model_name: str = "muq_mulan",
    limit: Limit = 10,
) -> SongsOut:
    """Find songs matching a natural-language description."""
    task = active_task(state, model_name, Purpose.TEXT)
    try:
        vector = state.text_embedder.embed(model_name, q)
    except TextEmbeddingUnavailableError as e:
        raise HTTPException(
            status_code=503,
            detail="text search needs the engine next to the server, which is not reachable",
        ) from e
    # Open the DB session only after embed() succeeds so the HTTP call does not hold a connection.
    with state.session_factory() as session:
        return _songs(nearest(session, task.model, task.profile, vector, limit))


@router.get("/{file_path:path}/similar")
def similar_songs(
    state: StateDep,
    session: SessionDep,
    file_path: str,
    model_name: str = "muq",
    limit: Limit = 10,
) -> SongsOut:
    """Find songs that sound like the given song."""
    task = active_task(state, model_name, Purpose.SIMILAR)
    track = track_by_path(session, file_path)
    vector = vector_of(session, task.model, task.profile, track.id) if track else None
    if track is None or vector is None:
        raise HTTPException(
            status_code=404, detail=f"{file_path} has not been analyzed with {model_name} yet"
        )
    hits = nearest(
        session,
        task.model,
        task.profile,
        vector,
        limit,
        exclude_track_id=track.id,
        csls_k=state.settings.similar_csls_k,
    )
    return _songs(hits)


AnalysisState = Literal["pending", "leased", "done", "failed"]


class TaskAnalysisOut(BaseModel):
    """Analysis state of a single track for one active model."""

    profile: str = Field(description="Active profile identifier for this model.")
    state: AnalysisState = Field(
        description=(
            "Current analysis state: pending (not yet analyzed or lease expired), "
            "leased, done, or failed."
        )
    )
    details: dict[str, Any] | None = Field(
        description="Optional model-specific analysis details, or null if none."
    )


class SongAnalysisOut(BaseModel):
    """Track metadata and per-model analysis states."""

    file_path: str
    title: str | None
    artist: str | None
    albumartist: str | None
    album: str | None
    genre: str | None
    duration_sec: float
    analyses: dict[str, TaskAnalysisOut]


@router.get("/{file_path:path}/analysis")
def song_analysis(state: StateDep, session: SessionDep, file_path: str) -> SongAnalysisOut:
    """Return the analysis state of a song for every active model."""
    track = track_by_path(session, file_path)
    if track is None:
        raise HTTPException(status_code=404, detail=f"{file_path} is not in the library")
    raw_analyses = track_analyses(session, track.id, state.active_tasks)
    analyses = {
        model_id: TaskAnalysisOut.model_validate(info) for model_id, info in raw_analyses.items()
    }
    return SongAnalysisOut(
        file_path=track.path,
        title=track.title,
        artist=track.artist,
        albumartist=track.albumartist,
        album=track.album,
        genre=track.genre,
        duration_sec=track.duration_sec,
        analyses=analyses,
    )
