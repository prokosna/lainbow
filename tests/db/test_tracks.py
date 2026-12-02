"""Tests for track-level db helpers (lainbow.db.tracks)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from lainbow.db.migrate import upgrade_to_head
from lainbow.db.schema import Analysis, AnalysisDetail, Track
from lainbow.db.tracks import TrackAnalysis, count_tracks, track_analyses, track_path
from lainbow.db.work import Task

pytestmark = pytest.mark.postgres


@pytest.fixture
def engine(clean_db: str) -> Iterator[Engine]:
    upgrade_to_head(clean_db)
    eng = create_engine(clean_db)
    yield eng
    eng.dispose()


def _add_track(session: Session, path: str) -> int:
    now = datetime.now(UTC)
    track = Track(
        path=path,
        duration_sec=120.0,
        mtime=now,
        size_bytes=1024,
        seen_at=now,
    )
    session.add(track)
    session.flush()
    return track.id


def test_count_tracks_empty_and_multiple(engine: Engine) -> None:
    with Session(engine) as session:
        assert count_tracks(session) == 0

        _add_track(session, "a/1.flac")
        _add_track(session, "a/2.flac")
        _add_track(session, "b/3.mp3")
        session.commit()

        assert count_tracks(session) == 3


def test_track_path_found_and_missing(engine: Engine) -> None:
    with Session(engine) as session:
        tid = _add_track(session, "artist/album/song.flac")
        session.commit()

        assert track_path(session, tid) == "artist/album/song.flac"
        assert track_path(session, tid + 999) is None


def test_track_analyses_states_and_details(engine: Engine) -> None:
    now = datetime.now(UTC)
    tasks = [
        Task("done_model", "p1"),
        Task("leased_model", "p1"),
        Task("expired_model", "p1"),
        Task("missing_model", "p1"),
        Task("failed_model", "p1"),
    ]
    with Session(engine) as session:
        tid = _add_track(session, "artist/song.flac")
        session.add_all(
            [
                Analysis(track_id=tid, model="done_model", profile="p1", state="done"),
                AnalysisDetail(
                    track_id=tid,
                    model="done_model",
                    profile="p1",
                    details={"bpm": 128},
                ),
                Analysis(
                    track_id=tid,
                    model="leased_model",
                    profile="p1",
                    state="leased",
                    lease_until=now + timedelta(minutes=5),
                ),
                Analysis(
                    track_id=tid,
                    model="expired_model",
                    profile="p1",
                    state="leased",
                    lease_until=now - timedelta(minutes=5),
                ),
                # missing_model intentionally has no row -> pending
                Analysis(track_id=tid, model="failed_model", profile="p1", state="failed"),
            ]
        )
        session.commit()

        got = track_analyses(session, tid, tasks)

    assert got == {
        "done_model": TrackAnalysis(profile="p1", state="done", details={"bpm": 128}),
        "leased_model": TrackAnalysis(profile="p1", state="leased", details=None),
        "expired_model": TrackAnalysis(profile="p1", state="pending", details=None),
        "missing_model": TrackAnalysis(profile="p1", state="pending", details=None),
        "failed_model": TrackAnalysis(profile="p1", state="failed", details=None),
    }
