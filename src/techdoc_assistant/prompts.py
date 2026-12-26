"""Промпты (инструкции для модели).

Все промпты вынесены в один модуль, чтобы их можно было версионировать и
сравнивать в экспериментах: изменение формулировки — это тоже эксперимент,
который должен отражаться в метриках (см. ``docs/evaluation.md``).
"""

from __future__ import annotations

import re

from techdoc_assistant.documents import Chunk

NO_ANSWER_MARKER = "В предоставленной документации нет информации для ответа на этот вопрос."

# Модели не всегда воспроизводят фразу-отказ дословно. Отказ определяем по началу
# ответа и первому предложению (а не по всему тексту), чтобы содержательный ответ
# с оговоркой в конце не превращался в отказ. Ссылки [n] и длина сами по себе
# отказ не отменяют: модели часто пишут «В документации не указан срок [2].»
_MARKER_PREFIX = NO_ANSWER_MARKER.rstrip(".").lower()
_NEGATION_RE = re.compile(
    r"\b(нет|отсутству\w*|не содерж\w*|не привед\w*|не указан\w*|не указал\w*|"
    r"не найден\w*|не задан\w*|не назван\w*|не описан\w*)\b",
    re.I,
)
_NOUN_RE = re.compile(r"(информаци\w*|сведени\w*|данн\w+)", re.I)
_SOURCE_RE = re.compile(
    r"(документ\w*|документаци\w*|контекст\w*|материал\w*|источник\w*|фрагмент\w*|руководств\w*)",
    re.I,
)
_ABSENCE_NEAR_SOURCE_RES = (
    re.compile(
        r"(нет|отсутству\w*|не содерж\w*|не привед\w*|не указан\w*|не указал\w*|не задан\w*)"
        r"[^.!?]{0,80}(документ\w*|документаци\w*|контекст\w*|источник\w*|фрагмент\w*|руководств\w*)",
        re.I,
    ),
    re.compile(
        r"(документ\w*|документаци\w*|контекст\w*|источник\w*|фрагмент\w*|руководств\w*)"
        r"[^.!?]{0,80}(нет|отсутству\w*|не содерж\w*|не привед\w*|не указан\w*|не указал\w*|не задан\w*)",
        re.I,
    ),
)
_CONTRAST_RE = re.compile(r"\b(но|однако|зато)\b", re.I)


def _is_absence_sentence(sentence: str) -> bool:
    if _NEGATION_RE.search(sentence) and _NOUN_RE.search(sentence) and _SOURCE_RE.search(sentence):
        return True
    return any(pattern.search(sentence) for pattern in _ABSENCE_NEAR_SOURCE_RES)


def is_refusal(text: str) -> bool:
    """Является ли ответ отказом («в документации нет сведений»).

    Правила:
    * пустой ответ — отказ;
    * ответ, начинающийся с фразы-маркера (даже с продолжением или ссылкой [n]), — отказ;
    * иначе смотрим первое предложение: если в нём есть отрицание отсутствия
      сведений и указание на документацию/источник — это отказ;
    * частичный ответ с противопоставлением («в документации нет X, но есть Y»)
      отказом не считается, если часть после «но/однако» сама не является отказом.
    """
    stripped = (text or "").strip()
    if not stripped:
        return True
    cleaned = re.sub(r"^[\s>*_`«\"']+", "", stripped)
    if cleaned.lower().startswith(_MARKER_PREFIX):
        return True

    first = re.split(r"(?<=[.!?])\s+|\n", cleaned, maxsplit=1)[0][:240]
    contrasts = list(_CONTRAST_RE.finditer(first))
    if contrasts:
        tail = first[contrasts[-1].end() :].strip()
        if tail and not _is_absence_sentence(tail):
            return False
        first = first[: contrasts[-1].start()]
    return _is_absence_sentence(first)


BASELINE_SYSTEM_PROMPT = f"""Ты — ассистент инженера по технической документации предприятия.
Отвечай только на основании фрагментов документации, приведённых в разделе «Контекст».

Правила:
1. Используй только сведения из контекста. Не привлекай внешние знания и не додумывай.
2. После каждого утверждения ставь ссылку на фрагмент-источник в квадратных скобках, например [1] или [2][3].
3. Если в контексте нет нужных сведений, ответь ровно одной фразой: «{NO_ANSWER_MARKER}»
4. Сохраняй точные значения, единицы измерения, коды ошибок и номера пунктов так, как они записаны в документе.
5. Отвечай на русском языке, кратко и по делу. Если уместно, используй нумерованный список шагов.
"""

SYSTEM_PROMPT = BASELINE_SYSTEM_PROMPT

STRICT_SYSTEM_PROMPT = BASELINE_SYSTEM_PROMPT + """
Дополнительные правила надёжности:
6. Сначала проверь, содержится ли в контексте прямой ответ именно на заданный вопрос. Похожая тема или упоминание отдельных слов вопроса ответом не являются.
7. Не переносить свойства одной ОС, архитектуры, модели или версии на другую. Не объединяй несвязанные фрагменты в новый факт.
8. Если вопрос требует значение, URL, пароль, ограничение или гарантию, а точного значения нет в контексте, выдай только фразу-отказ.
9. Не добавляй отказ после содержательного ответа. Не сообщай об отсутствии сведений, если уже ответил на вопрос.
"""


def get_system_prompt(profile: str = "baseline") -> str:
    if profile == "baseline":
        return BASELINE_SYSTEM_PROMPT
    if profile == "strict":
        return STRICT_SYSTEM_PROMPT
    raise ValueError(f"Неизвестный профиль промпта: {profile}")


VERIFICATION_SYSTEM_PROMPT = """Ты проверяешь ответ по технической документации.
Верни ровно одно слово SUPPORTED, только если каждое содержательное утверждение ответа прямо подтверждено контекстом и ответ относится к вопросу.
Верни ровно одно слово REJECT, если есть хотя бы одно неподтверждённое утверждение, неверная ссылка, противоречие или если ответа на вопрос в контексте нет.
Ничего не объясняй и не используй внешние знания."""


def build_verification_prompt(question: str, answer: str, chunks: list[Chunk]) -> str:
    return f"{build_user_prompt(question, chunks)}\n\nПроверяемый ответ: {answer}"


def verification_rejects(verdict: str) -> bool:
    return verdict.strip().upper() != "SUPPORTED"


USER_TEMPLATE = """Контекст:
{context}

Вопрос: {question}

Ответ:"""


def format_context(chunks: list[Chunk]) -> str:
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{number}] Источник: {chunk.label()} (файл: {chunk.doc_id})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    return USER_TEMPLATE.format(context=format_context(chunks), question=question.strip())


# ------------------------------------------------------------- LLM-as-judge
JUDGE_SYSTEM_PROMPT = """Ты — строгий эксперт, проверяющий ответы ассистента по технической документации.
Оцени ответ ассистента по трём критериям и верни результат строго в формате JSON без пояснений:
{
  "faithfulness": число от 0 до 1 — доля утверждений ответа, которые подтверждаются контекстом (1 — всё подтверждено, 0 — ничего),
  "completeness": число от 0 до 1 — насколько полно ответ покрывает эталонный ответ,
  "unsupported_claims": ["список утверждений, которых нет в контексте"]
}
Если ответ ассистента корректно сообщает, что информации в документации нет, и эталон это подтверждает, ставь faithfulness = 1 и completeness = 1."""

JUDGE_USER_TEMPLATE = """Вопрос: {question}

Контекст, который видел ассистент:
{context}

Эталонный ответ: {reference}

Ответ ассистента: {answer}"""
