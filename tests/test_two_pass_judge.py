"""Офлайн-тесты двухпроходной оценки (ответы -> выгрузка моделей -> судья) и чекпоинтов."""

import json
from pathlib import Path

import pytest

from techdoc_assistant import cli
from techdoc_assistant.evaluation import EvalSample, evaluate
from techdoc_assistant.evaluation.judge import JudgeVerdict
from techdoc_assistant.ollama_client import OllamaClient, OllamaError


class FakeJudge:
    def __init__(self, events: list[str], fail_at: int | None = None):
        self.events = events
        self.fail_at = fail_at
        self.calls = 0

    def judge(self, question, chunks, reference, answer) -> JudgeVerdict:
        self.calls += 1
        self.events.append(f"judge:{question}")
        if self.fail_at is not None and self.calls == self.fail_at:
            raise RuntimeError("обрыв судьи (тест)")
        assert chunks or answer
        return JudgeVerdict(faithfulness=0.8, completeness=0.6, unsupported_claims=[], parsed=True)


def _samples() -> list[EvalSample]:
    return [
        EvalSample(id="q1", question="код ошибки E12 перегрев шпинделя", reference_answer="E12", relevant_docs=["fs400_rukovodstvo_po_ekspluatacii.md"]),
        EvalSample(id="q2", question="датчик схода ленты", reference_answer="датчик", relevant_docs=["kl12_konveyer_poisk_neispravnostey.md"]),
        EvalSample(id="trap", question="пароль администратора", answerable=False),
    ]


def test_two_pass_order_and_unload_hook(extractive_pipeline):
    samples = _samples()
    events: list[str] = []
    orig_ask = extractive_pipeline.ask

    def tracked_ask(question, top_k=None):
        events.append(f"ask:{question}")
        return orig_ask(question)

    extractive_pipeline.ask = tracked_ask  # type: ignore[method-assign]
    judge = FakeJudge(events)
    p_progress: list[tuple[int, int]] = []
    j_progress: list[tuple[int, int]] = []

    report = evaluate(
        extractive_pipeline,
        samples,
        judge=judge,  # type: ignore[arg-type]
        progress=lambda i, n, r: p_progress.append((i, n)),
        judge_progress=lambda i, n, r: j_progress.append((i, n)),
        before_judge=lambda: events.append("unload"),
    )

    n = len(samples)
    assert events[:n] == [f"ask:{s.question}" for s in samples]
    assert events[n] == "unload"
    assert events[n + 1 :] == [f"judge:{s.question}" for s in samples]
    assert events.count("unload") == 1
    assert p_progress == [(i, n) for i in range(1, n + 1)]
    assert j_progress == [(i, n) for i in range(1, n + 1)]
    assert [r.sample_id for r in report.results] == ["q1", "q2", "trap"]
    assert report.aggregate()["judge/faithfulness"] == pytest.approx(0.8)


def test_resume_after_judge_crash_does_not_regenerate_answers(extractive_pipeline, tmp_path: Path):
    samples = _samples()
    ckpt = tmp_path / "ckpt.json"
    events: list[str] = []

    with pytest.raises(RuntimeError, match="обрыв судьи"):
        evaluate(
            extractive_pipeline,
            samples,
            judge=FakeJudge(events, fail_at=2),  # type: ignore[arg-type]
            before_judge=lambda: events.append("unload"),
            checkpoint_path=ckpt,
        )

    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert len(saved["results"]) == len(samples)
    assert sum(1 for r in saved["results"] if r["judge"] is not None) == 1
    assert all(len(v) > 0 for v in saved["contexts"].values())

    def forbidden_ask(question, top_k=None):
        raise AssertionError("ответчик не должен вызываться при resume")

    extractive_pipeline.ask = forbidden_ask  # type: ignore[method-assign]
    events2: list[str] = []
    report = evaluate(
        extractive_pipeline,
        samples,
        judge=FakeJudge(events2),  # type: ignore[arg-type]
        before_judge=lambda: events2.append("unload"),
        checkpoint_path=ckpt,
        resume=True,
    )
    assert events2[0] == "unload"
    assert len(events2) == 1 + len(samples) - 1  # unload + один недостающий вердикт
    assert all(r.judge is not None for r in report.results)


def test_separate_runs_answers_then_judge_and_config_guard(extractive_pipeline, tmp_path: Path):
    samples = _samples()
    ckpt = tmp_path / "ckpt.json"
    first = evaluate(extractive_pipeline, samples, checkpoint_path=ckpt)
    assert all(r.judge is None for r in first.results)

    def forbidden_ask(question, top_k=None):
        raise AssertionError("ответы уже в чекпоинте")

    extractive_pipeline.ask = forbidden_ask  # type: ignore[method-assign]
    events: list[str] = []
    second = evaluate(
        extractive_pipeline,
        samples,
        judge=FakeJudge(events),  # type: ignore[arg-type]
        before_judge=lambda: events.append("unload"),
        checkpoint_path=ckpt,
        resume=True,
    )
    assert all(r.judge is not None for r in second.results)

    with pytest.raises(ValueError, match="checkpoint_path"):
        evaluate(extractive_pipeline, samples, resume=True)

    extractive_pipeline.config.retrieval.top_k = 99
    with pytest.raises(ValueError, match="другой конфигурации"):
        evaluate(extractive_pipeline, samples, checkpoint_path=ckpt, resume=True)


def test_ollama_client_unload_contract(monkeypatch):
    client = OllamaClient()
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(client, "_post", lambda path, payload: calls.append((path, payload)) or {"done": True})
    client.unload("qwen3.5:9b")
    assert calls == [("/api/generate", {"model": "qwen3.5:9b", "prompt": "", "stream": False, "keep_alive": 0})]

    def broken(path, payload):
        raise OllamaError("нет соединения")

    monkeypatch.setattr(client, "_post", broken)
    client.unload("qwen3.5:9b")  # ошибка выгрузки только логируется, не роняет прогон


def test_cli_eval_two_pass_unload_and_resume(extractive_pipeline, tmp_path: Path, monkeypatch):
    extractive_pipeline.save_index()
    cfg_path = tmp_path / "config.yaml"
    extractive_pipeline.config.dump(cfg_path)
    dataset = tmp_path / "qa.jsonl"
    rows = [
        {"id": "q1", "question": "код ошибки E12 перегрев шпинделя", "reference_answer": "E12", "relevant_docs": ["fs400_rukovodstvo_po_ekspluatacii.md"]},
        {"id": "trap", "question": "пароль администратора", "answerable": False},
    ]
    dataset.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    events: list[str] = []
    monkeypatch.setattr(cli, "RagPipeline", lambda *a, **kw: extractive_pipeline)
    monkeypatch.setattr(cli.OllamaClient, "unload", lambda self, model: events.append(f"unload:{model}"))
    monkeypatch.setattr(cli, "LLMJudge", lambda llm: FakeJudge(events))

    ckpt = tmp_path / "ckpt.json"
    rep_json = tmp_path / "judged.json"
    # Для проверки выгрузки отвечающей модели запускаем не в --offline, но подменяем сборку пайплайна.
    args_online = ["eval", str(dataset), "-c", str(cfg_path), "--judge", "--judge-model", "qwen3.5:27b",
                   "--checkpoint", str(ckpt), "--report-json", str(rep_json)]
    assert cli.main(args_online) == 0

    unload_positions = [i for i, e in enumerate(events) if e.startswith("unload:")]
    first_judge = next(i for i, e in enumerate(events) if e.startswith("judge:"))
    assert unload_positions and max(unload_positions) < first_judge
    unloaded_models = {events[i].split(":", 1)[1] for i in unload_positions}
    assert unloaded_models == {
        extractive_pipeline.config.llm.model,
        extractive_pipeline.config.embeddings.model,
    }
    saved = json.loads(rep_json.read_text(encoding="utf-8"))
    assert all(r["judge"] is not None for r in saved["results"])

    # --resume без --checkpoint отклоняется до начала работы.
    with pytest.raises(SystemExit):
        cli.main(["eval", str(dataset), "-c", str(cfg_path), "--offline", "--resume"])
