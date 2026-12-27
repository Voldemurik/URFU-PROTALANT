"""Тонкий клиент HTTP API Ollama.

Используется голый ``requests`` вместо SDK: так в проекте нет «магии»,
каждый запрос к модели прозрачен и легко логируется/отлаживается.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

from techdoc_assistant.config import OllamaConfig

log = logging.getLogger(__name__)

# Поля ответа /api/chat, которые Ollama возвращает для профилирования скорости и токенов.
_CHAT_METRIC_KEYS = (
    "model",
    "created_at",
    "done_reason",
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
)


class OllamaError(RuntimeError):
    """Ошибка взаимодействия с сервером Ollama."""


class OllamaClient:
    def __init__(self, cfg: OllamaConfig | None = None):
        self.cfg = cfg or OllamaConfig()
        self.base_url = self.cfg.host.rstrip("/")
        self._session = requests.Session()
        self.last_chat_metrics: dict[str, Any] = {}

    # ----------------------------------------------------------------- utils
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self._session.post(url, json=payload, timeout=self.cfg.timeout)
        except requests.ConnectionError as exc:
            raise OllamaError(
                f"Не удалось подключиться к Ollama по адресу {self.base_url}. "
                "Убедитесь, что сервер запущен (команда `ollama serve`)."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaError(f"Таймаут запроса к {url} ({self.cfg.timeout} с)") from exc
        if response.status_code != 200:
            raise OllamaError(f"Ollama вернула {response.status_code}: {response.text[:500]}")
        return response.json()

    def _get(self, path: str) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self._session.get(url, timeout=self.cfg.timeout)
        except requests.ConnectionError as exc:
            raise OllamaError(f"Не удалось подключиться к Ollama по адресу {self.base_url}") from exc
        except requests.Timeout as exc:
            raise OllamaError(f"Таймаут запроса к {url} ({self.cfg.timeout} с)") from exc
        if response.status_code != 200:
            raise OllamaError(f"Ollama вернула {response.status_code}: {response.text[:500]}")
        return response.json()

    # ------------------------------------------------------------------- api
    def is_available(self) -> bool:
        try:
            self._session.get(f"{self.base_url}/api/version", timeout=3)
            return True
        except requests.RequestException:
            return False

    def version(self) -> str:
        return str(self._get("/api/version").get("version", "?"))

    def list_models(self) -> list[str]:
        data = self._get("/api/tags")
        return [m.get("name", "") for m in data.get("models", [])]

    def has_model(self, name: str) -> bool:
        wanted = name if ":" in name else f"{name}:latest"
        return wanted in set(self.list_models())

    def unload(self, model: str) -> None:
        """Выгрузить модель из памяти Ollama (``keep_alive: 0``), не генерируя токенов.

        Нужно между двумя проходами оценки, чтобы ответчик и эмбеддер освободили
        видеопамять под судью. Ошибка выгрузки не роняет прогон (модель выгрузится
        по стандартному таймеру keep_alive), а пишется в журнал.
        """
        try:
            self._post(
                "/api/generate",
                {"model": model, "prompt": "", "stream": False, "keep_alive": 0},
            )
        except (OllamaError, ValueError) as exc:
            log.warning("Не удалось явно выгрузить модель %s из Ollama: %s", model, exc)

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """Эмбеддинги для списка текстов (эндпоинт ``/api/embed``)."""
        if not texts:
            return []
        data = self._post("/api/embed", {"model": model, "input": texts})
        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(texts):
            raise OllamaError("Ollama вернула неожиданный ответ на запрос эмбеддингов")
        return embeddings

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        num_ctx: int | None = None,
        max_tokens: int | None = None,
        think: bool | None = None,
        json_mode: bool = False,
    ) -> str:
        """Один ход диалога без стриминга; возвращает текст ответа.

        Служебные счётчики последнего вызова (`eval_count`, `eval_duration`,
        `load_duration`, `prompt_eval_count`, длина скрытого `thinking` и т.п.)
        сохраняются в `self.last_chat_metrics` — на текст ответа они не влияют.
        """
        options: dict[str, Any] = {"temperature": temperature}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if max_tokens:
            options["num_predict"] = max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if think is not None:
            payload["think"] = think
        if json_mode:
            payload["format"] = "json"
        data = self._post("/api/chat", payload)
        message = data.get("message") or {}
        content = str(message.get("content", ""))
        metrics: dict[str, Any] = {key: data[key] for key in _CHAT_METRIC_KEYS if key in data}
        thinking = message.get("thinking")
        metrics["thinking_chars"] = len(str(thinking)) if thinking else 0
        metrics["response_chars"] = len(content)
        self.last_chat_metrics = metrics
        return content.strip()
