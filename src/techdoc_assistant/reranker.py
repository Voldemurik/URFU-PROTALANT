"""Необязательное переранжирование кандидатов кросс-энкодером."""

from __future__ import annotations

from typing import Protocol


class PairScorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Совместная оценка пары «вопрос — фрагмент» через sentence-transformers.

    Модель загружается лениво при первом поиске: обычный RAG не импортирует
    PyTorch и не требует необязательной зависимости ``rerank``.
    """

    def __init__(self, model: str, *, device: str = "cpu", batch_size: int = 8):
        self.model_name = model
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    'Для переранжирования установите `pip install -e ".[rerank]"`.'
                ) from exc
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self._load().predict(
            [(query, text) for text in texts],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]
