"""Track-level helpers shared by the server."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from lainbow.db.schema import Analysis, AnalysisDetail, NeighborStat
from lainbow.db.work import Task


def forget_analysis(session: Session, track_id: int) -> None:
    """Delete every analysis result of a track so that it is analyzed again.

    Removes `analyses`, `analysis_details`, and `neighbor_stats` rows and the track's vectors
    in every runtime vector table that exists (including tables of models that are no longer
    registered).
    """
    session.execute(delete(Analysis).where(Analysis.track_id == track_id))
    session.execute(delete(AnalysisDetail).where(AnalysisDetail.track_id == track_id))
    session.execute(delete(NeighborStat).where(NeighborStat.track_id == track_id))
    names = session.execute(
        text(
            "SELECT table_name FROM information_schema.tables "
            r"WHERE table_schema = current_schema() AND table_name LIKE 'vectors\_%'"
        )
    ).scalars()
    quote = session.get_bind().dialect.identifier_preparer.quote
    for name in list(names):
        session.execute(text(f"DELETE FROM {quote(name)} WHERE track_id = :tid"), {"tid": track_id})


def track_analyses(session: Session, track_id: int, tasks: Sequence[Task]) -> dict[str, Any]:
    """Return the analysis state and details of a track for each given task."""
    result: dict[str, Any] = {}
    for task in tasks:
        row = session.execute(
            select(Analysis.state, Analysis.lease_until, Analysis.lease_until > func.now()).where(
                Analysis.track_id == track_id,
                Analysis.model == task.model,
                Analysis.profile == task.profile,
            )
        ).first()
        state = "pending"
        if row is not None and (row.state != "leased" or row[2]):
            state = row.state
        details = session.scalar(
            select(AnalysisDetail.details).where(
                AnalysisDetail.track_id == track_id,
                AnalysisDetail.model == task.model,
                AnalysisDetail.profile == task.profile,
            )
        )
        result[task.model] = {"profile": task.profile, "state": state, "details": details}
    return result


__all__ = ["forget_analysis", "track_analyses"]
