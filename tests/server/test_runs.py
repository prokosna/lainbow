"""Tests for the run executor."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any, get_args

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from lainbow.db.migrate import upgrade_to_head
from lainbow.db.schema import Run
from lainbow.db.session import make_session_factory
from lainbow.server.runs import (
    RUN_KINDS,
    RunExecutor,
    RunInterruptedError,
    RunKind,
    count_runs,
    get_run,
)


@pytest.fixture
def engine(clean_db: str) -> Iterator[Engine]:
    upgrade_to_head(clean_db)
    eng = create_engine(clean_db)
    yield eng
    eng.dispose()


@pytest.fixture
def factory(engine: Engine) -> sessionmaker[Session]:
    return make_session_factory(engine)


def wait_done(factory: sessionmaker[Session], run_id: Any) -> Run:
    for _ in range(200):
        with factory() as s:
            run = get_run(s, run_id)
            assert run is not None
            if run.state in ("succeeded", "failed"):
                return run
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_run_kinds_matches_literal() -> None:
    assert get_args(RunKind) == RUN_KINDS


@pytest.mark.postgres
def test_success(factory: sessionmaker[Session]) -> None:
    ex = RunExecutor(factory)
    rid = ex.submit("scan", lambda: {"n": 1})
    run = wait_done(factory, rid)
    ex.shutdown()
    assert run.state == "succeeded"
    assert run.detail == {"n": 1}
    assert run.started_at is not None
    assert run.finished_at is not None


@pytest.mark.postgres
def test_failure(factory: sessionmaker[Session]) -> None:
    def boom() -> dict[str, Any]:
        raise ValueError("boom")

    ex = RunExecutor(factory)
    run = wait_done(factory, ex.submit("scan", boom))
    ex.shutdown()
    assert run.state == "failed"
    assert run.error == "boom"
    assert run.finished_at is not None


@pytest.mark.postgres
def test_duplicate_submit(factory: sessionmaker[Session]) -> None:
    gate = threading.Event()
    ex = RunExecutor(factory)
    first = ex.submit("scan", lambda: (gate.wait(10), {})[1])
    assert ex.submit("scan", lambda: {}) == first
    assert ex.submit("vacuum", lambda: {}) == first
    assert ex.submit("analyze", lambda: {}) != first
    assert ex.submit("neighbors", lambda: {}) != first
    gate.set()
    wait_done(factory, first)
    second = ex.submit("scan", lambda: {})
    assert second != first
    ex.shutdown()


@pytest.mark.postgres
def test_neighbors_lane_does_not_block_scan(factory: sessionmaker[Session]) -> None:
    nb_started = threading.Event()
    nb_gate = threading.Event()
    ex = RunExecutor(factory)

    def slow_neighbors() -> dict[str, Any]:
        nb_started.set()
        nb_gate.wait(10)
        return {"ok": True}

    nb_id = ex.submit("neighbors", slow_neighbors)
    assert nb_started.wait(5)

    scan_id = ex.submit("scan", lambda: {"scanned": 1})
    scan_run = wait_done(factory, scan_id)
    assert scan_run.state == "succeeded"

    nb_gate.set()
    nb_run = wait_done(factory, nb_id)
    assert nb_run.state == "succeeded"
    ex.shutdown()


@pytest.mark.postgres
def test_shutdown_sets_stop_event(factory: sessionmaker[Session]) -> None:
    started = threading.Event()
    ex = RunExecutor(factory)
    assert not ex.stop_event.is_set()

    def cooperative_job() -> dict[str, Any]:
        started.set()
        ex.stop_event.wait(10)
        return {"stopped": ex.stop_event.is_set()}

    rid = ex.submit("neighbors", cooperative_job)
    assert started.wait(5)
    ex.shutdown()
    assert ex.stop_event.is_set()
    run = wait_done(factory, rid)
    assert run.state == "succeeded"
    assert run.detail == {"stopped": True}


@pytest.mark.postgres
def test_shutdown_interrupted_job_records_failed(factory: sessionmaker[Session]) -> None:
    started = threading.Event()
    ex = RunExecutor(factory)

    def interrupted_job() -> dict[str, Any]:
        started.set()
        ex.stop_event.wait(10)
        if ex.stop_event.is_set():
            raise RunInterruptedError("interrupted")
        return {"ok": True}

    rid = ex.submit("neighbors", interrupted_job)
    assert started.wait(5)
    ex.shutdown()
    run = wait_done(factory, rid)
    assert run.state == "failed"
    assert run.error == "interrupted"
    assert run.finished_at is not None


@pytest.mark.postgres
def test_interrupted_rows(factory: sessionmaker[Session]) -> None:
    import uuid

    rid = uuid.uuid4()
    with factory() as s:
        s.add(Run(id=rid, kind="scan", state="running"))
        s.commit()
    ex = RunExecutor(factory)
    ex.shutdown()
    with factory() as s:
        run = get_run(s, rid)
        assert run is not None
        assert (run.state, run.error) == ("failed", "interrupted")


@pytest.mark.postgres
def test_count_runs_by_state(factory: sessionmaker[Session]) -> None:
    import uuid

    with factory() as s:
        assert count_runs(s, "pending") == 0
        assert count_runs(s, "running") == 0
        s.add_all(
            [
                Run(id=uuid.uuid4(), kind="scan", state="pending"),
                Run(id=uuid.uuid4(), kind="analyze", state="pending"),
                Run(id=uuid.uuid4(), kind="neighbors", state="running"),
                Run(id=uuid.uuid4(), kind="vacuum", state="succeeded"),
                Run(id=uuid.uuid4(), kind="scan", state="failed"),
            ]
        )
        s.commit()

    with factory() as s:
        assert count_runs(s, "pending") == 2
        assert count_runs(s, "running") == 1
        assert count_runs(s, "succeeded") == 1
        assert count_runs(s, "failed") == 1
