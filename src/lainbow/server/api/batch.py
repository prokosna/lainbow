"""Batch endpoints used by Sola MPD: scan, vacuum and task status."""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session, sessionmaker

from lainbow.db import work
from lainbow.db.schema import Run
from lainbow.server.library import scan
from lainbow.server.runs import RunKind, RunState, get_run
from lainbow.server.state import ServerState, SessionDep, StateDep

router = APIRouter(prefix="/api/v1/batch")


class RunOut(BaseModel):
    """Public view of a run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: RunKind
    state: RunState
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    detail: dict[str, Any]
    error: str | None


def make_scan_job(
    session_factory: sessionmaker[Session], music_dir: Path
) -> Callable[[], dict[str, Any]]:
    """Build the job that scans the configured music folder."""

    def job() -> dict[str, Any]:
        return dataclasses.asdict(scan(session_factory, music_dir))

    return job


def _submit(state: ServerState, session: Session, kind: RunKind) -> RunOut:
    job = make_scan_job(state.session_factory, state.settings.music_dir)
    run_id = state.executor.submit(kind, job)
    return _load(session, run_id)


def _load(session: Session, run_id: uuid.UUID) -> RunOut:
    run: Run | None = get_run(session, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return RunOut.model_validate(run)


@router.post("/scan/run")
def run_scan(state: StateDep, session: SessionDep) -> RunOut:
    """Start a library scan."""
    return _submit(state, session, "scan")


@router.post("/vacuum/run", deprecated=True)
def run_vacuum(state: StateDep, session: SessionDep) -> RunOut:
    """Deprecated: same as POST /api/v1/batch/scan/run (a v2 scan also removes deleted tracks).

    Kept for v1 clients.
    """
    return _submit(state, session, "vacuum")


@router.post("/analyze/run")
def run_analyze(state: StateDep, session: SessionDep) -> RunOut:
    """Give failed tracks another chance (analysis itself runs continuously)."""
    session_factory = state.session_factory
    tasks = state.active_tasks

    def job() -> dict[str, Any]:
        retried: dict[str, Any] = {}
        with session_factory() as job_session:
            for task in tasks:
                retried[task.model] = work.retry_failed(
                    job_session, model=task.model, profile=task.profile
                )
            job_session.commit()
        return retried

    run_id = state.executor.submit("analyze", job)
    return _load(session, run_id)


@router.get("/tasks/{run_id}")
def get_task(session: SessionDep, run_id: uuid.UUID) -> RunOut:
    """Return the status of a run."""
    return _load(session, run_id)
