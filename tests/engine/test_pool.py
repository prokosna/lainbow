"""Unit tests for ModelPool: lifecycle, pinning, text capability, and thread safety."""

import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from fakes import FakeModel

from lainbow.engine.models.base import AudioModel, EmbedResult
from lainbow.engine.pool import ModelPool


class AudioOnlyModel:
    """Implements AudioModel without TextModel."""

    def __init__(self, model_id: str) -> None:
        self.id = model_id
        self.loaded: str | None = None
        self.unloads = 0

    def load(self, device: str) -> None:
        self.loaded = device

    def unload(self) -> None:
        self.loaded = None
        self.unloads += 1

    def embed(self, clips: Sequence[npt.NDArray[np.float32]]) -> EmbedResult:
        return EmbedResult(embedding=np.ones(4, dtype=np.float32))


def test_load_initial_together_loads_all_and_skips_already_loaded() -> None:
    log: list[str] = []
    a, b = FakeModel("a"), FakeModel("b")
    a.log = b.log = log
    pool = ModelPool({"a": a, "b": b}, device="cuda", loading="together", loaded={"a"})

    pool.load_initial()

    assert log == ["load b"]
    assert b.loaded == "cuda"
    assert a.loaded is None  # skipped because "a" was already in `loaded`


def test_load_initial_sequential_loads_only_pinned() -> None:
    log: list[str] = []
    a, b, c = FakeModel("a"), FakeModel("b"), FakeModel("c")
    a.log = b.log = c.log = log
    pool = ModelPool(
        {"a": a, "b": b, "c": c},
        device="cpu",
        loading="sequential",
        pinned=frozenset({"b"}),
    )

    pool.load_initial()

    assert log == ["load b"]
    assert a.loaded is None
    assert b.loaded == "cpu"
    assert c.loaded is None


def test_activate_and_switch_to_sequential_preserve_pinned() -> None:
    log: list[str] = []
    a, b, c = FakeModel("a"), FakeModel("b"), FakeModel("c")
    a.log = b.log = c.log = log
    pool = ModelPool(
        {"a": a, "b": b, "c": c},
        device="cpu",
        loading="together",
        pinned=frozenset({"b"}),
        loaded={"a", "b", "c"},
    )

    pool.switch_to_sequential(keep="c")
    assert pool.loading == "sequential"
    assert log == ["unload a"]
    assert a.unloads == 1
    assert b.unloads == 0
    assert c.unloads == 0

    log.clear()
    pool.activate("a")
    assert log == ["unload c", "load a"]
    assert b.unloads == 0


def test_has_text_model_and_embed_text_reject_non_text_models() -> None:
    models: dict[str, AudioModel] = {
        "audio_only": AudioOnlyModel("audio_only"),
        "with_text": FakeModel("with_text"),
    }
    pool = ModelPool(models, loaded=models)

    assert pool.has_text_model("with_text") is True
    assert pool.has_text_model("audio_only") is False
    assert pool.has_text_model("missing") is False

    out = pool.embed_text("with_text", "hello")
    assert len(out) > 0

    with pytest.raises(KeyError):
        pool.embed_text("audio_only", "hello")
    with pytest.raises(KeyError):
        pool.embed_text("missing", "hello")


def test_embed_and_embed_text_are_serialized_across_threads() -> None:
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    class TrackingModel(FakeModel):
        def _track(self) -> None:
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.02)
            with state_lock:
                active -= 1

        def embed(self, clips: Sequence[npt.NDArray[np.float32]]) -> EmbedResult:
            self._track()
            return super().embed(clips)

        def embed_text(self, text: str) -> npt.NDArray[np.floating[Any]]:
            self._track()
            return super().embed_text(text)

    model = TrackingModel("m")
    pool = ModelPool({"m": model}, loaded={"m"})
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def run_audio() -> None:
        try:
            barrier.wait(timeout=2.0)
            for _ in range(3):
                pool.embed("m", [np.zeros(16, dtype=np.float32)])
        except BaseException as exc:
            errors.append(exc)

    def run_text() -> None:
        try:
            barrier.wait(timeout=2.0)
            for _ in range(3):
                pool.embed_text("m", "query")
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run_audio),
        threading.Thread(target=run_audio),
        threading.Thread(target=run_text),
        threading.Thread(target=run_text),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert errors == []
    assert max_active == 1
