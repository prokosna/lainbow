"""Thread-safe pool managing model loading, unloading, and inference."""

import logging
import threading
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from lainbow.engine.loading import Loading
from lainbow.engine.models.base import AudioModel, EmbedResult, TextModel

__all__ = ["ModelPool"]

logger = logging.getLogger(__name__)


class ModelPool:
    """Owns the engine's models and serializes loading, unloading, and inference."""

    def __init__(
        self,
        models: Mapping[str, AudioModel],
        *,
        device: str = "cpu",
        loading: Loading = "together",
        pinned: frozenset[str] = frozenset(),
    ) -> None:
        self._models = dict(models)
        self._device = device
        self._loading: Loading = loading
        self._pinned = pinned
        self._loaded: set[str] = set()
        # Lock order: acquire _model_locks[mid] before _state_lock; never the reverse.
        self._state_lock = threading.Lock()
        self._model_locks: dict[str, threading.RLock] = {
            mid: threading.RLock() for mid in self._models
        }

    @property
    def model_ids(self) -> tuple[str, ...]:
        """Return all model ids managed by this pool."""
        return tuple(self._models)

    @property
    def loading(self) -> Loading:
        """Return the current loading mode."""
        with self._state_lock:
            return self._loading

    def _unload_if_loaded(self, model_id: str) -> None:
        with self._model_locks[model_id]:
            with self._state_lock:
                should_unload = model_id in self._loaded and model_id not in self._pinned
            if should_unload:
                self._models[model_id].unload()
                with self._state_lock:
                    self._loaded.discard(model_id)

    def load_initial(self) -> None:
        """Load all models in ``together`` mode, or only pinned models in ``sequential`` mode."""
        with self._state_lock:
            targets = [
                mid
                for mid in self._models
                if (self._loading == "together" or mid in self._pinned) and mid not in self._loaded
            ]
        for model_id in targets:
            with self._model_locks[model_id]:
                with self._state_lock:
                    should_load = (
                        self._loading == "together" or model_id in self._pinned
                    ) and model_id not in self._loaded
                if should_load:
                    self._models[model_id].load(self._device)
                    with self._state_lock:
                        self._loaded.add(model_id)

    def activate(self, model_id: str) -> None:
        """Load ``model_id`` and unload all other non-pinned models."""
        with self._state_lock:
            to_unload = sorted(self._loaded - self._pinned - {model_id})
        for other in to_unload:
            self._unload_if_loaded(other)
        with self._model_locks[model_id]:
            with self._state_lock:
                should_load = model_id not in self._loaded
            if should_load:
                self._models[model_id].load(self._device)
                with self._state_lock:
                    self._loaded.add(model_id)

    def switch_to_sequential(self, keep: str) -> None:
        """Unload all non-pinned models except ``keep`` and switch to sequential loading."""
        logger.warning("out of GPU memory with all models loaded; switching to sequential loading")
        with self._state_lock:
            to_unload = sorted(self._loaded - self._pinned - {keep})
            self._loading = "sequential"
        for model_id in to_unload:
            self._unload_if_loaded(model_id)

    def embed(self, model_id: str, clips: Sequence[npt.NDArray[np.float32]]) -> EmbedResult:
        """Run audio embedding for ``model_id`` under the model's lock."""
        with self._model_locks[model_id]:
            return self._models[model_id].embed(clips)

    def has_text_model(self, model_id: str) -> bool:
        """Return True if ``model_id`` exists and implements ``TextModel``."""
        model = self._models.get(model_id)
        return model is not None and isinstance(model, TextModel)

    def embed_text(self, model_id: str, text: str) -> npt.NDArray[np.floating[Any]]:
        """Run text embedding for ``model_id`` under the model's lock."""
        model: object = self._models.get(model_id)
        if not isinstance(model, TextModel):
            raise KeyError(model_id)
        with self._model_locks[model_id]:
            return model.embed_text(text)
