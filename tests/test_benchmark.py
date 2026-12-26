"""Проверки оценочных наборов, включая русский бенчмарк LinuxCNC-RU-110 (v2)."""

from pathlib import Path

import pytest

from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.metrics import must_include_coverage
from techdoc_assistant.evaluation.validate import validate
from techdoc_assistant.prompts import is_refusal

ROOT = Path(__file__).parents[1]
DOC = "LinuxCNC_Getting_and_Running_10_pages.md"


def test_linuxcnc_ru_benchmark_v2_structure():
    path = ROOT / "data/eval/linuxcnc_ru_110.jsonl"
    samples = load_dataset(path)
    assert len(samples) == 110
    assert len({sample.id for sample in samples}) == 110
    assert {sample.id for sample in samples} == {f"lc{i:02d}" for i in range(1, 111)}
    assert len({sample.question for sample in samples}) == 110
    traps = [s for s in samples if not s.answerable]
    answered = [s for s in samples if s.answerable]
    assert len(traps) == 16
    assert len(answered) == 94
    assert all(s.benchmark_language == "ru" for s in samples)
    assert all(bool(s.relevant_docs) == s.answerable for s in samples)

    # Порядок перемешан: ловушки не свалены в конец файла.
    positions = [i for i, s in enumerate(samples) if not s.answerable]
    assert max(positions) - min(positions) < 100 or min(positions) < 40
    assert min(positions) < 40, "ловушки должны быть перемешаны по файлу, а не идти сплошным хвостом"

    # У всех отвечаемых: русский эталон без бэктиков, must_include входит в эталон, есть пробы.
    md_text = (ROOT / "data/test_docs" / DOC).read_text(encoding="utf-8")
    for s in answered:
        assert "`" not in s.reference_answer
        assert must_include_coverage(s.reference_answer, s.must_include) == 1.0
        assert s.must_include
        assert s.relevant_chunks
        for probe in s.relevant_chunks:
            assert probe in md_text

    # Все 16 ловушек распознаются текущим детектором по эталону.
    for s in traps:
        assert is_refusal(s.reference_answer), s.id
        assert not s.must_include and not s.relevant_chunks


def test_linuxcnc_ru_benchmark_dev_holdout_split():
    full = load_dataset(ROOT / "data/eval/linuxcnc_ru_110.jsonl")
    holdout = load_dataset(ROOT / "data/eval/holdout.jsonl")

    dev = [s for s in full if s.split == "dev"]
    ho = [s for s in full if s.split == "holdout"]
    assert len(dev) == 55 and len(ho) == 55
    assert sum(not s.answerable for s in dev) == 8
    assert sum(not s.answerable for s in ho) == 8
    assert not ({s.id for s in dev} & {s.id for s in ho})

    # Файл holdout.jsonl содержит ровно строки split == "holdout" в том же порядке.
    assert [s.to_dict() for s in holdout] == [s.to_dict() for s in ho]


@pytest.mark.parametrize(
    ("name", "docs_root", "min_samples", "min_traps", "retrieval_only"),
    [
        ("sample_qa.jsonl", "data/sample_docs", 10, 2, False),
        ("bm25_morphology_qa.jsonl", "data/sample_docs", 30, 0, True),
        ("linuxcnc_getting_running_qa.jsonl", "data/test_docs", 40, 5, False),
        ("linuxcnc_getting_running_first10_qa.jsonl", "data/test_docs", 10, 0, False),
        ("linuxcnc_ru_110.jsonl", "data/test_docs", 100, 10, False),
        ("holdout.jsonl", "data/test_docs", 50, 5, False),
    ],
)
def test_all_datasets_pass_validator(name, docs_root, min_samples, min_traps, retrieval_only):
    errors = validate(
        ROOT / "data/eval" / name,
        ROOT / docs_root,
        min_samples=min_samples,
        min_traps=min_traps,
        retrieval_only=retrieval_only,
    )
    assert errors == []


def test_legacy_must_include_fixed_without_changing_reference():
    samples = load_dataset(ROOT / "data/eval/linuxcnc_getting_running_qa.jsonl")
    by_id = {s.id: s for s in samples}
    assert by_id["lc06"].must_include == ["real-time kernel", "Raspbian"]
    assert by_id["lc32"].must_include == ["PREEMPT_RT", "default kernel"]
    first10 = load_dataset(ROOT / "data/eval/linuxcnc_getting_running_first10_qa.jsonl")
    assert [s.id for s in first10] == [s.id for s in samples[:10]]
    for a, b in zip(first10, samples[:10], strict=True):
        assert a.reference_answer == b.reference_answer
