"""Проверка структуры JSONL-наборов и связей вопросов с документами и эталонами."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.metrics import must_include_coverage

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_CHUNK_ID_RE = re.compile(r"^.+#\d+$")


def _loose(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return re.sub(r"\s+", " ", text).strip()


def validate(
    dataset_path: Path,
    docs_root: Path,
    min_samples: int = 1,
    min_traps: int = 0,
    *,
    retrieval_only: bool = False,
) -> list[str]:
    """Вернуть список ошибок разметки, не изменяя проверяемые файлы.

    ``retrieval_only=True`` отключает требование непустого ``must_include`` у
    отвечаемых вопросов — для наборов, которые оценивают только поиск.
    """
    dataset_path = Path(dataset_path)
    docs_root = Path(docs_root)
    errors: list[str] = []
    try:
        samples = load_dataset(dataset_path)
    except (OSError, ValueError) as exc:
        return [str(exc)]

    if len(samples) < min_samples:
        errors.append(f"Вопросов {len(samples)}, требуется не менее {min_samples}")
    traps = sum(not sample.answerable for sample in samples)
    if traps < min_traps:
        errors.append(f"Ловушек {traps}, требуется не менее {min_traps}")

    for value, count in Counter(sample.id for sample in samples).items():
        if count > 1:
            errors.append(f"Повторяющийся id {value!r}: {count} записей")
    for value, count in Counter(sample.question.strip().casefold() for sample in samples).items():
        if count > 1:
            errors.append(f"Повторяющийся вопрос {value!r}: {count} записей")

    doc_text_cache: dict[str, str] = {}

    def doc_text(doc_id: str) -> str:
        if doc_id not in doc_text_cache:
            path = docs_root / doc_id
            doc_text_cache[doc_id] = (
                path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
            )
        return doc_text_cache[doc_id]

    for sample in samples:
        prefix = f"{sample.id}: "
        if not sample.id.strip():
            errors.append(prefix + "пустой id")
        if not sample.question.strip():
            errors.append(prefix + "пустой вопрос")
        if not sample.reference_answer.strip():
            errors.append(prefix + "пустой эталонный ответ")
        if not sample.tags:
            errors.append(prefix + "нет тегов")
        if sample.split not in {"", "dev", "holdout"}:
            errors.append(prefix + f"некорректный split {sample.split!r} (ожидается dev, holdout или пусто)")
        if sample.answerable and not sample.relevant_docs:
            errors.append(prefix + "для отвечаемого вопроса не указан relevant_docs")
        if not sample.answerable and sample.relevant_docs:
            errors.append(prefix + "у ловушки relevant_docs должен быть пустым")
        if not sample.answerable and sample.must_include:
            errors.append(prefix + "у ловушки must_include должен быть пустым")
        if not sample.answerable and sample.relevant_chunks:
            errors.append(prefix + "у ловушки relevant_chunks должен быть пустым")
        if sample.answerable and not sample.must_include and not retrieval_only:
            errors.append(prefix + "для отвечаемого вопроса нет обязательных фактов")
        if any(not fact.strip() for fact in sample.must_include):
            errors.append(prefix + "пустой элемент must_include")

        for doc_id in sample.relevant_docs:
            doc_path = Path(doc_id)
            if doc_path.is_absolute() or ".." in doc_path.parts:
                errors.append(prefix + f"небезопасный путь документа {doc_id!r}")
            elif not (docs_root / doc_path).is_file():
                errors.append(prefix + f"документ не найден: {docs_root / doc_path}")

        if sample.answerable and sample.must_include:
            if must_include_coverage(sample.reference_answer, sample.must_include) < 1.0:
                missing = [
                    fact
                    for fact in sample.must_include
                    if must_include_coverage(sample.reference_answer, [fact]) < 1.0
                ]
                errors.append(
                    f"{prefix}обязательные факты must_include отсутствуют в reference_answer: {missing}"
                )
            source_text = _loose("\n".join(doc_text(d) for d in sample.relevant_docs))
            for fact in sample.must_include:
                stripped = fact.strip()
                if len(stripped) >= 2 and not _CYRILLIC_RE.search(stripped):
                    if source_text and _loose(stripped) not in source_text:
                        errors.append(
                            f"{prefix}технический факт {fact!r} из must_include не найден в relevant_docs"
                        )

        if sample.answerable and sample.relevant_chunks:
            source_text = _loose("\n".join(doc_text(d) for d in sample.relevant_docs))
            for item in sample.relevant_chunks:
                if _CHUNK_ID_RE.match(item.strip()):
                    continue
                if len(_loose(item)) < 12:
                    errors.append(
                        f"{prefix}элемент relevant_chunks {item!r} короче 12 символов и не похож на chunk_id"
                    )
                elif source_text and _loose(item) not in source_text:
                    errors.append(
                        f"{prefix}фрагмент-цитата из relevant_chunks не найден в relevant_docs: {item[:60]!r}"
                    )

    return errors
