"""Офлайн-тесты серверной матрицы связок (без Ollama и инференсов)."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from techdoc_assistant.config import Config
from techdoc_assistant.embeddings import HashingEmbedder
from techdoc_assistant.evaluation.judge import JudgeVerdict
from techdoc_assistant.llm import FakeLLM
from techdoc_assistant.rag import RagPipeline

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location("run_server_matrix", ROOT / "scripts" / "run_server_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


class FakeOllamaClient:
    def __init__(self, models: list[str]):
        self.models = models
        self.unloaded: list[str] = []

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return self.models

    def unload(self, model: str) -> None:
        self.unloaded.append(model)


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    doc = tmp_path / "doc.md"
    doc.write_text("# Настройка\n\nКод ошибки E12 означает перегрев шпинделя. Остудите шпиндель 20 минут.\n", encoding="utf-8")
    ds = tmp_path / "qa.jsonl"
    rows = [
        {"id": "q1", "question": "код ошибки E12 перегрев шпинделя", "reference_answer": "E12", "must_include": ["E12"], "relevant_docs": ["doc.md"], "split": "holdout"},
        {"id": "q2", "question": "сколько минут остужать шпиндель", "reference_answer": "20 минут", "must_include": ["20"], "relevant_docs": ["doc.md"], "split": "holdout"},
        {"id": "trap1", "question": "пароль root", "answerable": False, "split": "holdout"},
        {"id": "dev1", "question": "код E12", "reference_answer": "E12", "relevant_docs": ["doc.md"], "split": "dev"},
    ]
    ds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return doc, ds


def _args(tmp_path: Path, doc: Path, ds: Path, **overrides):
    base = dict(
        pairs=list(mod.DEFAULT_PAIRS),
        dataset=str(ds),
        document=str(doc),
        config=str(ROOT / "config.example.yaml"),
        split="holdout",
        limit=None,
        prompt_profile=None,
        verification=None,
        output_dir=str(tmp_path / "out"),
        fresh=False,
        skip_preflight=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_default_pairs_are_owner_three():
    assert list(mod.DEFAULT_PAIRS) == [
        "qwen3.5:4b=qwen3.5:9b",
        "qwen3.5:9b=qwen3.5:27b",
        "qwen3.5:4b=qwen3.5:27b",
    ]
    assert mod.parse_pair("qwen3.5:4b=qwen3.5:9b") == ("qwen3.5:4b", "qwen3.5:9b")
    with pytest.raises(argparse.ArgumentTypeError):
        mod.parse_pair("qwen3.5:4b:qwen3.5:9b")


def test_preflight_missing_models_lists_pull_commands():
    client = FakeOllamaClient(["qwen3.5:4b"])
    cfg = Config()
    with pytest.raises(SystemExit) as exc:
        mod.preflight_models(client, [("qwen3.5:4b", "qwen3.5:27b")], cfg)
    msg = str(exc.value)
    assert "ollama pull qwen3.5:27b" in msg
    assert "ollama pull qwen3-embedding:0.6b" in msg
    assert "ollama pull qwen3.5:4b\n" not in msg + "\n"  # 4b уже есть


def test_answer_cache_reuse_and_judge_resume(tmp_path: Path):
    doc, ds = _inputs(tmp_path)
    client = FakeOllamaClient(["qwen3.5:4b", "qwen3.5:9b", "qwen3.5:27b", "qwen3-embedding:0.6b"])
    fake_llms: dict[str, FakeLLM] = {}
    events: list[str] = []

    def pipeline_factory(cfg):
        fake = FakeLLM(lambda system, user: "Перегрев — код E12, остыть 20 минут [1]." if "Отказ" not in user else "Ответ [1].")
        fake_llms[cfg.llm.model] = fake
        pipe = RagPipeline(cfg, embedder=HashingEmbedder(), llm=fake)
        orig_ask = pipe.ask

        def tracked_ask(question, top_k=None):
            events.append(f"ask:{cfg.llm.model}")
            return orig_ask(question)

        pipe.ask = tracked_ask
        return pipe

    judge_calls: dict[str, int] = {}
    fail_once = {"armed": True}

    class FakeJudge:
        def __init__(self, model: str):
            self.model = model

        def judge(self, question, chunks, reference, answer):
            judge_calls[self.model] = judge_calls.get(self.model, 0) + 1
            events.append(f"judge:{self.model}")
            if self.model == "qwen3.5:27b" and fail_once["armed"] and question.startswith("сколько"):
                fail_once["armed"] = False
                raise RuntimeError("обрыв 27b (тест)")
            return JudgeVerdict(faithfulness=0.9, completeness=0.8, parsed=True)

    def judge_factory(cl, jcfg):
        return FakeJudge(jcfg.model)

    # 1) Первый запуск падает на судье 27b в паре 9b→27b (4b→9b к этому моменту уже завершена).
    with pytest.raises(RuntimeError, match="обрыв 27b"):
        mod.run_matrix(
            _args(tmp_path, doc, ds, pairs=["qwen3.5:4b=qwen3.5:9b", "qwen3.5:4b=qwen3.5:27b"]),
            client=client,
            pipeline_factory=pipeline_factory,
            judge_factory=judge_factory,
        )

    # Ответчик 4b сгенерировал только 3 вопроса holdout (не 6 на две связки!).
    assert sum(1 for e in events if e == "ask:qwen3.5:4b") == 3
    assert "ask:qwen3.5:9b" not in events

    # 2) Повторный запуск + третья связка 9b→27b.
    rows = mod.run_matrix(
        _args(tmp_path, doc, ds),  # все три связки по умолчанию
        client=client,
        pipeline_factory=pipeline_factory,
        judge_factory=judge_factory,
    )
    # 4b ответы НЕ перегенерировались; новые ответы дала только 9b (3 вопроса).
    assert sum(1 for e in events if e == "ask:qwen3.5:4b") == 3
    assert sum(1 for e in events if e == "ask:qwen3.5:9b") == 3
    # Всего 3 пары в сводке, все судьи оценили все 3 вопроса, неразобранных JSON нет.
    assert len(rows) == 3
    for row in rows:
        assert row["summary"]["samples"] == 3
        assert row["judge_unparsed"] == 0
        assert row["summary"]["judge/faithfulness"] == pytest.approx(0.9)
        assert Path(row["report_json"]).is_file()
        assert Path(row["report_md"]).is_file()

    summary_md = (Path(tmp_path) / "out" / "summary.md").read_text(encoding="utf-8")
    assert "qwen3.5:4b" in summary_md and "qwen3.5:27b" in summary_md
    assert (Path(tmp_path) / "out" / "summary.csv").is_file()
    # Модели выгружались между фазами.
    assert "qwen3.5:27b" in client.unloaded or "qwen3.5:4b" in client.unloaded


def test_split_and_limit_filtering(tmp_path: Path):
    doc, ds = _inputs(tmp_path)
    samples = mod.select_samples(ds, split="dev")
    assert [s.id for s in samples] == ["dev1"]
    samples = mod.select_samples(ds, split="holdout", limit=2)
    assert [s.id for s in samples] == ["q1", "q2"]
    with pytest.raises(ValueError):
        mod.select_samples(ds, split="holdout", limit=0)


def test_embedding_model_flag_isolated_index_cache_and_preflight(tmp_path: Path):
    doc, ds = _inputs(tmp_path)
    cfg_default = Config()
    cfg_bge = Config()
    cfg_bge.embeddings.model = "bge-m3"
    samples = mod.select_samples(ds, split="dev")
    assert mod._answer_cache_key(cfg_default, "sha", samples) != mod._answer_cache_key(cfg_bge, "sha", samples)

    with pytest.raises(SystemExit) as exc:
        mod.preflight_models(FakeOllamaClient(["qwen3-embedding:0.6b"]), [("qwen3.5:4b", "qwen3.5:27b")], cfg_bge)
    assert "ollama pull bge-m3" in str(exc.value)

    seen_models: list[str] = []
    client = FakeOllamaClient(["qwen3.5:4b", "qwen3.5:27b", "bge-m3"])

    def pipeline_factory(cfg):
        seen_models.append(cfg.embeddings.model)
        return RagPipeline(cfg, embedder=HashingEmbedder(), llm=FakeLLM("Код E12 [1]."))

    class OkJudge:
        def judge(self, question, chunks, reference, answer):
            from techdoc_assistant.evaluation.judge import JudgeVerdict

            return JudgeVerdict(faithfulness=1.0, completeness=1.0, parsed=True)

    rows = mod.run_matrix(
        _args(
            tmp_path,
            doc,
            ds,
            pairs=["qwen3.5:4b=qwen3.5:27b"],
            split="dev",
            embedding_model="bge-m3",
            prompt_profile="strict",
            verification=False,
        ),
        client=client,
        pipeline_factory=pipeline_factory,
        judge_factory=lambda cl, jcfg: OkJudge(),
    )
    assert seen_models == ["bge-m3"]
    assert rows[0]["summary"]["samples"] == 1
    out = tmp_path / "out"
    run_meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert run_meta["base_config"]["embeddings"]["model"] == "bge-m3"
    assert run_meta["base_config"]["answer"]["prompt_profile"] == "strict"
    assert run_meta["base_config"]["answer"]["verification"] is False
    assert (out / "indexes").is_dir()


def test_embedding_model_cli_option_parsed():
    parser = mod.build_parser()
    args = parser.parse_args(["--embedding-model", "bge-m3", "--prompt-profile", "strict", "--no-verification"])
    assert args.embedding_model == "bge-m3"
    assert args.prompt_profile == "strict"
    assert args.verification is False
    # Обратная совместимость ручного Namespace без поля embedding_model проверяется в старом тесте выше.
