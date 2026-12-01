"""Thread-safe pool managing model loading, unloading, and inference."""

import logging
import threading
from collections.abc import Collection, Mapping, Sequence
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
        loaded: Collection[str] | None = None,
    ) -> None:
        self._models = dict(models)
        self._device = device
        self._loading: Loading = loading
        self._pinned = pinned
        self._loaded: set[str] = set(loaded) if loaded is not None else set()
        self._lock = threading.RLock()

    @property
    def model_ids(self) -> tuple[str, ...]:
        """Return all model ids managed by this pool."""
        return tuple(self._models)

    @property
    def loading(self) -> Loading:
        """Return the current loading mode."""
        with self._lock:
            return self._loading

    def load_initial(self) -> None:
        """Load all models in ``together`` mode, or only pinned models in ``sequential`` mode."""
        with self._lock:
            for model_id, model in self._models.items():
                if (
                    self._loading == "together" or model_id in self._pinned
                ) and model_id not in self._loaded:
                    model.load(self._device)
                    self._loaded.add(model_id)

    def activate(self, model_id: str) -> None:
        """Load ``model_id`` and unload all other non-pinned models."""
        with self._lock:
            for other in sorted(self._loaded - self._pinned - {model_id}):
                self._models[other].unload()
                self._loaded.discard(other)
            if model_id not in self._loaded:
                self._models[model_id].load(self._device)
                self._loaded.add(model_id)

    def switch_to_sequential(self, keep: str) -> None:
        """Unload all non-pinned models except ``keep`` and switch to sequential loading."""
        with self._lock:
            logger.warning(
                "out of GPU memory with all models loaded; switching to sequential loading"
            )
            for model_id in sorted(self._loaded - self._pinned - {keep}):
                self._models[model_id].unload()
                self._loaded.discard(model_id)
            self._loading = "sequential"

    def embed(self, model_id: str, clips: Sequence[npt.NDArray[np.float32]]) -> EmbedResult:
        """Run audio embedding for ``model_id`` under the pool lock."""
        with self._lock:
            return self._models[model_id].embed(clips)

    def has_text_model(self, model_id: str) -> bool:
        """Return True if ``model_id`` exists and implements ``TextModel``."""
        with self._lock:
            model = self._models.get(model_id)
            return model is not None and isinstance(model, TextModel)

    def embed_text(self, model_id: str, text: str) -> npt.NDArray[np.floating[Any]]:
        """Run text embedding for ``model_id`` under the pool lock."""
        with self._lock:
            model: object = self._models.get(model_id)
            if not isinstance(model, TextModel):
                raise KeyError(model_id)
            return model.embed_text(text)
