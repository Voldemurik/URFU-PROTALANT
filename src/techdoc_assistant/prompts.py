"""Промпты (инструкции для модели).

Все промпты вынесены в один модуль, чтобы их можно было версионировать и
сравнивать в экспериментах: изменение формулировки — это тоже эксперимент,
который должен отражаться в метриках (см. ``docs/evaluation.md``).
"""

from __future__ import annotations

import re

from techdoc_assistant.documents import Chunk

NO_ANSWER_MARKER = "В предоставленной документации нет информации для ответа на этот вопрос."

# Модели не всегда воспроизводят фразу-отказ дословно; считаем отказом и короткий
# ответ без ссылок, где есть отрицание + «информация/сведения/данные» + упоминание
# документации/контекста («в документации нет сведений о…», «данные … отсутствуют»).
_NEGATION_RE = re.compile(r"\b(нет|отсутству\w*|не содерж\w*|не привед\w*|не указан\w*|не найден\w*)\b", re.I)
_NOUN_RE = re.compile(r"(информаци\w*|сведени\w*|данн\w+)", re.I)
_SOURCE_RE = re.compile(r"(документ\w*|контекст\w*|материал\w*|источник\w*|фрагмент\w*)", re.I)
_CITATION_RE = re.compile(r"\[\d{1,3}\]")


def is_refusal(text: str) -> bool:
    """Отказ: точная фраза-маркер либо короткий ответ «в документации нет сведений» без ссылок."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if NO_ANSWER_MARKER.rstrip(".").lower() in stripped.lower():
        return True
    if len(stripped) > 200 or _CITATION_RE.search(stripped):
        return False
    return bool(_NEGATION_RE.search(stripped) and _NOUN_RE.search(stripped) and _SOURCE_RE.search(stripped))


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


def get_system_prompt(profile: str = "strict") -> str:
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
