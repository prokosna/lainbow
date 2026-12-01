"""Library and analysis statistics."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, create_model
from sqlalchemy import func, select

from lainbow.core import models
from lainbow.db import work
from lainbow.db.schema import Run, Track
from lainbow.server.state import SessionDep, StateDep

router = APIRouter(prefix="/api/v1")


class AnalysisProgressOut(BaseModel):
    """Per-model analysis progress for the active profile."""

    profile: str = Field(description="Active profile identifier for this model.")
    done: int = Field(description="Tracks analyzed with the active profile.")
    failed: int = Field(description="Tracks whose analysis failed with the active profile.")
    leased: int = Field(description="Tracks currently held by an engine for analysis.")
    pending: int = Field(description="Tracks not analyzed yet and not currently leased.")


class StatsOut(BaseModel):
    """Library and analysis statistics.

    Dynamic ``songs_with_<model>`` fields are added from ``MODELS`` for compatibility
    with Sola MPD. New clients should read ``analysis`` instead.
    """

    model_config = ConfigDict(extra="allow")

    total_songs: int = Field(description="Number of tracks in the library.")
    pending_tasks: int = Field(
        description=(
            "Number of background runs (scan, vacuum, analyze, neighbor stats) waiting to start. "
            "Not the number of tracks waiting for analysis; see analysis for that. "
            "Kept under this name for compatibility with Sola MPD."
        )
    )
    running_tasks: int = Field(
        description=(
            "Number of background runs (scan, vacuum, analyze, neighbor stats) currently running. "
            "Not the number of tracks being analyzed; see analysis for that. "
            "Kept under this name for compatibility with Sola MPD."
        )
    )
    analysis: dict[str, AnalysisProgressOut] = Field(
        description="Per active model, analysis progress of its active profile."
    )


_songs_with_fields: dict[str, Any] = {
    f"songs_with_{model_id}": (
        int,
        Field(
            description=(
                f"Tracks analyzed with {model_id} (same as analysis.{model_id}.done; "
                "0 if the model is not active). Kept for Sola MPD."
            )
        ),
    )
    for model_id in models.MODELS
}

_StatsResponse: type[StatsOut] = create_model(
    "StatsResponse",
    __doc__=StatsOut.__doc__,
    __base__=StatsOut,
    **_songs_with_fields,
)


@router.get("/stats", response_model=_StatsResponse)
def get_stats(state: StateDep, session: SessionDep) -> StatsOut:
    """Return song counts per model and the state of background runs."""
    analysis: dict[str, AnalysisProgressOut] = {}
    done: dict[str, int] = {}
    total_songs = session.scalar(select(func.count()).select_from(Track)) or 0
    for task in state.active_tasks:
        p = work.progress(session, model=task.model, profile=task.profile)
        done[task.model] = p.done
        analysis[task.model] = AnalysisProgressOut(
            profile=task.profile,
            done=p.done,
            failed=p.failed,
            leased=p.leased,
            pending=p.pending,
        )
    pending_tasks = (
        session.scalar(select(func.count()).select_from(Run).where(Run.state == "pending")) or 0
    )
    running_tasks = (
        session.scalar(select(func.count()).select_from(Run).where(Run.state == "running")) or 0
    )
    songs_with = {f"songs_with_{model}": done.get(model, 0) for model in models.MODELS}
    return _StatsResponse(
        total_songs=total_songs,
        pending_tasks=pending_tasks,
        running_tasks=running_tasks,
        analysis=analysis,
        **songs_with,
    )
