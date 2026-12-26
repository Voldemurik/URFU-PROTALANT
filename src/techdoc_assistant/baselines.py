"""Базовые (baseline) ответчики, с которыми сравнивается LLM.

Любую метрику нужно с чем-то сравнивать. Экстрактивный бейзлайн отвечает
текстом самого релевантного фрагмента — без генерации вообще. Если LLM
не обгоняет его по метрикам, значит, генерация только вредит.
"""

from __future__ import annotations

import re

from techdoc_assistant.markdown_utils import truncate_markdown
from techdoc_assistant.prompts import NO_ANSWER_MARKER

_BLOCK_RE = re.compile(r"^\[(\d+)\] Источник: .*?\n(.*?)(?=\n\n\[\d+\] Источник: |\n\nВопрос: )", re.S | re.M)


class ExtractiveLLM:
    """Возвращает текст первого фрагмента контекста со ссылкой [1].

    Это офлайн-заглушка без языковой модели: она механически копирует кусок
    найденного фрагмента и поэтому почти никогда не отказывается отвечать
    (даже на вопросы-ловушки) и не перефразирует текст.
    """

    name = "extractive"

    def __init__(self, max_chars: int = 600):
        self.max_chars = max_chars

    def generate(self, system: str, user: str, *, json_mode: bool = False) -> str:
        match = _BLOCK_RE.search(user)
        if not match:
            return NO_ANSWER_MARKER
        text = match.group(2).strip()
        # Резервируем 4 символа под суффикс « [1]» и обрезаем без разрыва ссылок.
        text = truncate_markdown(text, max(1, self.max_chars - 4))
        return f"{text} [1]"
