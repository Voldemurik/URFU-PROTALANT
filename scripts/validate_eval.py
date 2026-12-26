"""Проверить структуру JSONL-набора и связи вопросов с документами."""

from __future__ import annotations

import argparse
from pathlib import Path

from techdoc_assistant.evaluation import load_dataset
from techdoc_assistant.evaluation.validate import validate

__all__ = ["main", "validate"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--docs-root", type=Path, required=True, help="каталог, относительно которого указаны relevant_docs")
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument("--min-traps", type=int, default=0)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="набор только для оценки поиска: не требовать непустой must_include",
    )
    args = parser.parse_args()

    errors = validate(
        args.dataset,
        args.docs_root,
        args.min_samples,
        args.min_traps,
        retrieval_only=args.retrieval_only,
    )
    if errors:
        for error in errors:
            print(f"ОШИБКА: {error}")
        return 1

    samples = load_dataset(args.dataset)
    traps = sum(not sample.answerable for sample in samples)
    documents = {doc for sample in samples for doc in sample.relevant_docs}
    print(
        f"OK: {len(samples)} вопросов, {traps} ловушек "
        f"({traps / len(samples):.1%}), документов: {len(documents)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
