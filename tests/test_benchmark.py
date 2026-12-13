from pathlib import Path

from techdoc_assistant.evaluation.dataset import load_dataset


def test_linuxcnc_ru_benchmark_size_and_traps():
    path = Path(__file__).parents[1] / "data/eval/linuxcnc_ru_110.jsonl"
    samples = load_dataset(path)
    assert len(samples) == 110
    assert len({sample.id for sample in samples}) == 110
    assert len({sample.question for sample in samples}) == 110
    assert sum(not sample.answerable for sample in samples) == 16
    assert all(sample.benchmark_language == "ru" for sample in samples)
    assert all(bool(sample.relevant_docs) == sample.answerable for sample in samples)
