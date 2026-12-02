"""Runs: background jobs (scan, vacuum, analyze, neighbors) recorded in `runs`."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, Literal, cast, get_args

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from lainbow.db.schema import Run

logger = logging.getLogger(__name__)

RunKind = Literal["scan", "vacuum", "analyze", "neighbors"]
RUN_KINDS: tuple[RunKind, ...] = cast(tuple[RunKind, ...], get_args(RunKind))
RunState = Literal["pending", "running", "succeeded", "failed"]

_DEDUP_GROUPS: dict[RunKind, tuple[RunKind, ...]] = {
    "scan": ("scan", "vacuum"),
    "vacuum": ("scan", "vacuum"),
    "analyze": ("analyze",),
    "neighbors": ("neighbors",),
}


class RunInterruptedError(Exception):
    """Raised when a background run is interrupted by a cooperative stop signal."""


class RunExecutor:
    """Runs background jobs across two 1-worker lanes and records them in `runs`."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lainbow-run")
        self._neighbors_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="lainbow-neighbors"
        )
        self._stop = threading.Event()
        self._closed = False
        with session_factory() as session:
            session.execute(
                update(Run)
                .where(Run.state.in_(("pending", "running")))
                .values(state="failed", error="interrupted", finished_at=datetime.now(UTC))
            )
            session.commit()

    @property
    def stop_event(self) -> threading.Event:
        """Return the cooperative stop event set on shutdown."""
        return self._stop

    def submit(self, kind: RunKind, job: Callable[[], Mapping[str, Any]]) -> uuid.UUID:
        """Queue a job; return the id of an active run in the same dedup group if there is one."""
        kinds = _DEDUP_GROUPS[kind]
        with self._lock:
            if self._closed:
                raise RuntimeError("executor is shut down")
            with self._session_factory() as session:
                active = session.execute(
                    select(Run.id).where(Run.kind.in_(kinds), Run.state.in_(("pending", "running")))
                ).first()
                if active is not None:
                    return active[0]
                run_id = uuid.uuid4()
                session.add(Run(id=run_id, kind=kind, state="pending"))
                session.commit()
            pool = self._neighbors_pool if kind == "neighbors" else self._pool
            pool.submit(self._execute, run_id, job)
            return run_id

    def _execute(self, run_id: uuid.UUID, job: Callable[[], Mapping[str, Any]]) -> None:
        self._update(run_id, state="running", started_at=datetime.now(UTC))
        try:
            detail = dict(job())
        except RunInterruptedError:
            logger.info("run %s interrupted", run_id)
            self._update(run_id, state="failed", error="interrupted", finished_at=datetime.now(UTC))
        except Exception as e:
            logger.exception("run %s failed", run_id)
            self._update(run_id, state="failed", error=str(e), finished_at=datetime.now(UTC))
        else:
            self._update(run_id, state="succeeded", detail=detail, finished_at=datetime.now(UTC))

    def _update(self, run_id: uuid.UUID, **values: Any) -> None:
        with self._session_factory() as session:
            session.execute(update(Run).where(Run.id == run_id).values(**values))
            session.commit()

    def shutdown(self) -> None:
        """Stop accepting new runs, signal cooperative stop, and wait for the queued ones."""
        with self._lock:
            self._closed = True
            self._stop.set()
        self._pool.shutdown(wait=True)
        self._neighbors_pool.shutdown(wait=True)


def get_run(session: Session, run_id: uuid.UUID) -> Run | None:
    """Return a run by id, or None."""
    return session.get(Run, run_id)


def count_runs(session: Session, state: RunState) -> int:
    """Return the number of runs in the given state."""
    return session.scalar(select(func.count()).select_from(Run).where(Run.state == state)) or 0


__all__ = [
    "RUN_KINDS",
    "RunExecutor",
    "RunInterruptedError",
    "RunKind",
    "RunState",
    "count_runs",
    "get_run",
]
