"""Помощники для аккуратной обрезки Markdown без поломанных ссылок и кода."""

from __future__ import annotations

import re

_MD_SPAN_RE = re.compile(r"\[[^\]]*\]\([^)]*\)|`[^`\n]*`")


def _spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _MD_SPAN_RE.finditer(text)]


def _outside_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return all(not (start < pos < end) for start, end in spans)


def truncate_markdown(text: str, limit: int) -> str:
    """Обрезать текст до ``limit`` символов, не разрывая ``[текст](url)`` и `` `код` ``.

    Если предельная длина меньше самой первой Markdown-конструкции, текст
    обрезается перед ней (может получиться просто «…»), чтобы в отчёте не
    оставалось битых ссылок вида ``[Downloads page](https:…``.
    """
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"

    spans = _spans(text)
    budget = limit - 1  # оставляем место под многоточие
    cut = budget

    # Сдвигаем границу влево, пока она не окажется вне ссылок и inline-кода.
    for _ in range(len(spans) + 1):
        moved = False
        for start, end in spans:
            if start < cut < end:
                cut = start
                moved = True
        if not moved:
            break

    # Стараемся обрезать по пробелу (но не внутри Markdown-конструкции).
    space_cut = text.rfind(" ", max(0, budget - 40), cut + 1)
    if space_cut > 0 and _outside_spans(space_cut, spans):
        cut = space_cut

    head = text[:cut].rstrip()
    if not head:
        # Весь бюджет занят одной длинной конструкцией — пробуем взять её целиком,
        # если она помещается в limit вместе с многоточием.
        if spans and spans[0][0] == 0 and spans[0][1] <= budget:
            return text[: spans[0][1]] + "…"
        return "…"
    return head + "…"
