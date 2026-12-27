"""Тесты исправлений качества оценки и UX, сделанных по аудиту 26.12.2026 (период 1)."""

from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path

import pytest

from techdoc_assistant.baselines import ExtractiveLLM
from techdoc_assistant.cli import main as cli_main
from techdoc_assistant.config import Config
from techdoc_assistant.documents import Chunk, Document
from techdoc_assistant.embeddings import HashingEmbedder
from techdoc_assistant.evaluation import metrics as m
from techdoc_assistant.evaluation.dataset import EvalSample
from techdoc_assistant.evaluation.runner import EvalReport, score_sample
from techdoc_assistant.llm import FakeLLM
from techdoc_assistant.markdown_utils import truncate_markdown
from techdoc_assistant.prompts import NO_ANSWER_MARKER, is_refusal
from techdoc_assistant.rag import RagPipeline

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------- is_refusal
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (NO_ANSWER_MARKER, True),
        (f"{NO_ANSWER_MARKER} [1]", True),
        (f"**{NO_ANSWER_MARKER}**", True),
        ("В предоставленной документации нет информации о паролях администратора [1].", True),
        ("Производитель не указал конкретный гарантийный срок в предоставленных фрагментах документации.", True),
        ("Производитель не указал в документации конкретный гарантийный срок [2].", True),
        ("К сожалению, в предоставленных фрагментах руководства отсутствуют сведения о коде ошибки ERR-99, поэтому я не могу назвать причину.", True),
        (
            "Мигающий красный индикатор ERR указывает на перегрев [1]. "
            "В предоставленной документации нет информации о других индикаторах.",
            False,
        ),
        (
            "Пароль администратора по умолчанию — plcbak [1]. В остальных разделах документации нет информации о резервном коде.",
            False,
        ),
        ("Производитель не указал точную массу, но масса в корпусе IP54 составляет 12 кг [1].", False),
        ("Устройство не поддерживает режим X [1].", False),
        # v3 (1.1.6): «Нет» — это ответ «да/нет», а не «нет информации», даже рядом с «документация»
        (
            "Нет, не все приложения из раздела Apps предлагаются для копирования; в документации "
            "указано, что копируются только те приложения, которые были полезным образом изменены "
            "пользователем [1].",
            False,
        ),
        (
            "Нет, в документации указано, что «amd64» означает «64-бит» и не является специфичным "
            "для процессоров AMD; система будет работать на любой 64-битной x86-системе [2].",
            False,
        ),
        ("Нет, для этого нужно 24 В, что прямо сказано в руководстве [1].", False),
        # Настоящие отказы с голым «нет» продолжают распознаваться
        ("В руководстве нет нужной информации по этой команде [1].", True),
        ("В предоставленных фрагментах нет никаких сведений о пароле root.", True),
        ("Нет информации об этом в документации.", True),
        ("В документации нет IP-адреса Configuration Selector.", True),
        ("В документации нет пароля root.", True),
        ("Нет, данные о гарантии есть в документации на стр. 3 [1].", False),
        ("Нет, сведения о пароле есть в руководстве [1].", False),
        ("", True),
    ],
)
def test_is_refusal_v3(text: str, expected: bool):
    assert is_refusal(text) is expected


# ------------------------------------------------------------ markdown cut
def _assert_markdown_closed(s: str) -> None:
    pos = 0
    while True:
        idx = s.find("](", pos)
        if idx == -1:
            break
        assert s.find(")", idx + 2) != -1, f"Незакрытая ссылка: {s!r}"
        pos = idx + 2
    assert s.count("`") % 2 == 0, f"Незакрытый inline-код: {s!r}"


def test_truncate_markdown_never_breaks_links_or_code():
    text = "Software for LinuxCNC to download is presented on the project’s [Downloads page](https://linuxcnc.org/downloads/) and mirrored."
    for limit in range(10, 105, 3):
        cut = truncate_markdown(text, limit)
        assert len(cut) <= limit
        _assert_markdown_closed(cut)

    code = "Запустите `ollama pull qwen3-embedding:0.6b` для загрузки модели эмбеддингов."
    for limit in (15, 25, 40, 60):
        out = truncate_markdown(code, limit)
        assert out.count("`") % 2 == 0


def test_extractive_baseline_does_not_cut_markdown_urls():
    body = (
        "Software for LinuxCNC to download is presented on the project’s "
        "[Downloads page](https://linuxcnc.org/downloads/) where you can choose packages. "
        "Use `zsync` to resume downloads of large images without losing progress. " * 3
    )
    llm = ExtractiveLLM(max_chars=600)
    out = llm.generate("", f"[1] Источник: test\n{body}\n\nВопрос: где скачать?")
    assert len(out) <= 600
    assert "](https:" not in out or "](https://linuxcnc.org/downloads/)" in out
    assert "](https:…" not in out


# -------------------------------------------------------- raw_answer / verify
def test_answer_keeps_raw_text_before_verification(offline_config):
    offline_config.answer.verification = True
    offline_config.answer.prompt_profile = "strict"
    calls = {"n": 0}

    def responder(system: str, user: str) -> str:
        calls["n"] += 1
        return "Выдуманное значение 42 [1]." if calls["n"] == 1 else "REJECT"

    llm = FakeLLM(responder)
    pipeline = RagPipeline(offline_config, embedder=HashingEmbedder(), llm=llm)
    pipeline.ingest_documents([Document(doc_id="a.md", source="a.md", text="Код E12 означает перегрев шпинделя.", title="A")])
    ans = pipeline.ask("Что означает E12?")
    assert ans.verification_rejected is True
    assert ans.raw_answer == "Выдуманное значение 42 [1]."
    assert ans.raw_refused is False
    assert ans.refused is True and ans.text == NO_ANSWER_MARKER
    row = score_sample(EvalSample(id="s1", question="q", reference_answer="E12", must_include=["E12"]), ans)
    assert row.raw_answer == "Выдуманное значение 42 [1]."
    assert row.verification_rejected is True
    summary = EvalReport([row]).aggregate()
    assert summary["verification/rejected_rate"] == 1.0


# ------------------------------------------------------ chunk metrics by text
def test_chunk_metrics_support_substrings_and_ids():
    scores = m.chunk_relevance_scores(
        ["d#0", "d#1"],
        ["Введение в устройство.", "Перегрев шпинделя соответствует коду ошибки E12."],
        ["Перегрев шпинделя соответствует"],
    )
    assert scores == {"recall": 1.0, "hit_rate": 1.0, "mrr": 0.5}
    # Маленькие строки не матчатся как подстрока
    scores2 = m.chunk_relevance_scores(["d#0", "d#1"], ["a", "1"], ["1"])
    assert scores2["recall"] == 0.0


# ------------------------------------------------------- link_url / dedup
def test_chunk_link_url_encodes_spaces_and_page():
    chunk = Chunk(
        chunk_id="a#0",
        doc_id="a.pdf",
        source="docs/My File.pdf",
        text="t",
        position=0,
        metadata={"page_start": 6},
    )
    assert chunk.link_url() == "docs/My%20File.pdf#page=6"
    plain = Chunk(chunk_id="b#0", doc_id="b.md", source="data\\b.md", text="t", position=0)
    assert plain.link_url() == "data/b.md"


def test_reingest_replaces_same_doc_without_duplicates(tmp_path, offline_config, caplog):
    offline_config.index_dir = tmp_path / "index"
    pipeline = RagPipeline(offline_config, embedder=HashingEmbedder(), llm=FakeLLM("x"))
    doc1 = Document(doc_id="a.md", source="a.md", text="Код E12 — перегрев. " * 40, title="A")
    doc2 = Document(doc_id="b.md", source="b.md", text="Датчик схода ленты L1. " * 40, title="B")
    pipeline.ingest_documents([doc1, doc2])
    b_count_before = sum(1 for c in pipeline.store.chunks if c.doc_id == "b.md")
    # Повторная индексация того же doc_id заменяет старые фрагменты, не дублируя их
    new_doc = Document(doc_id="a.md", source="a.md", text="Новый текст про код E12. " * 40, title="A")
    pipeline.ingest_documents([new_doc])
    assert sum(1 for c in pipeline.store.chunks if c.doc_id == "b.md") == b_count_before
    a_chunks = [c for c in pipeline.store.chunks if c.doc_id == "a.md"]
    from techdoc_assistant.chunking import split_documents

    assert len(a_chunks) == len(split_documents([new_doc], offline_config.chunking))
    a_texts = " ".join(c.text for c in a_chunks)
    assert "Новый текст" in a_texts and "Код E12 — перегрев" not in a_texts

    saved = pipeline.save_index()
    offline_config.chunking.chunk_size = 400
    other = RagPipeline(offline_config, embedder=HashingEmbedder(), llm=FakeLLM("x"))
    with caplog.at_level(logging.WARNING):
        other.load_index(saved)
    assert "параметрами разбиения" in caplog.text


# ------------------------------------------------------------------- CLI
class _FakeOllamaClient:
    models: list[str] = ["qwen3.5:0.8b"]

    def __init__(self, cfg):
        pass

    def is_available(self) -> bool:
        return True

    def version(self) -> str:
        return "0.0-test"

    def list_models(self) -> list[str]:
        return list(self.models)


def test_doctor_handles_sentence_transformers_embeddings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("techdoc_assistant.cli.OllamaClient", _FakeOllamaClient)
    cfg_st = tmp_path / "st.yaml"
    cfg_st.write_text(
        "embeddings:\n  provider: sentence_transformers\n  model: BAAI/bge-m3\nindex_dir: " + str(tmp_path / "idx") + "\n",
        encoding="utf-8",
    )
    rc = cli_main(["doctor", "-c", str(cfg_st)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "sentence_transformers" in out
    assert "ollama pull BAAI/bge-m3" not in out

    cfg_ollama = tmp_path / "ollama.yaml"
    cfg_ollama.write_text("embeddings:\n  provider: ollama\n  model: missing-emb:1b\n", encoding="utf-8")
    rc2 = cli_main(["doctor", "-c", str(cfg_ollama)])
    out2 = capsys.readouterr().out
    assert rc2 == 1
    assert "ollama pull missing-emb:1b" in out2


def test_cli_ingest_append_and_search_link(tmp_path, capsys):
    idx = tmp_path / "idx"
    f1 = tmp_path / "one.md"
    f2 = tmp_path / "two.md"
    f1.write_text("# Первая\n\nКод E12 означает перегрев шпинделя станка.\n", encoding="utf-8")
    f2.write_text("# Вторая\n\nДатчик L1 следит за сходом ленты конвейера.\n", encoding="utf-8")

    assert cli_main(["ingest", str(f1), "--offline", "--index-dir", str(idx)]) == 0
    assert cli_main(["ingest", str(f2), "--offline", "--index-dir", str(idx), "--append"]) == 0
    lines = (idx / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    # Повторный ingest того же файла с --append заменяет, а не дублирует
    assert cli_main(["ingest", str(f2), "--offline", "--index-dir", str(idx), "--append"]) == 0
    lines2 = (idx / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines2) == 2
    assert (idx / "meta.json").exists()

    assert cli_main(["search", "перегрев шпинделя", "--offline", "--index-dir", str(idx)]) == 0
    out = capsys.readouterr().out
    assert "Источник:" in out


# ------------------------------------------------------- run_final_benchmark
def _load_bench_module():
    spec = importlib.util.spec_from_file_location("run_final_benchmark", ROOT / "scripts" / "run_final_benchmark.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_final_benchmark_index_isolation_resume_and_split(tmp_path, monkeypatch):
    mod = _load_bench_module()
    doc = tmp_path / "manual.md"
    doc.write_text("# Руководство\n\nКод E12 означает перегрев шпинделя.\n\nКод E13 означает сход ленты.\n", encoding="utf-8")
    rows = [
        {"id": "a", "question": "Что означает E12?", "reference_answer": "E12", "relevant_docs": [str(doc)], "must_include": ["E12"], "answerable": True, "tags": ["t"], "split": "dev"},
        {"id": "b", "question": "Что означает E13?", "reference_answer": "E13", "relevant_docs": [str(doc)], "must_include": ["E13"], "answerable": True, "tags": ["t"], "split": "holdout"},
        {"id": "c", "question": "Какой пароль?", "reference_answer": "нет", "answerable": False, "tags": ["trap"], "split": "holdout"},
    ]
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    cfg_path = tmp_path / "cfg.yaml"
    Config().dump(cfg_path)

    def fake_pipeline(config):
        cfg = Config.load(cfg_path)
        cfg.index_dir = config.index_dir
        return RagPipeline(cfg, embedder=HashingEmbedder(), llm=FakeLLM("E12 [1]"))

    monkeypatch.setattr(mod, "RagPipeline", fake_pipeline)
    out = tmp_path / "run"
    import sys

    argv = [
        "run_final_benchmark.py",
        str(doc),
        str(dataset),
        "--config",
        str(cfg_path),
        "--output-dir",
        str(out),
        "--split",
        "holdout",
        "--limit",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert mod.main() == 0
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["count"] == 1 and data["results"][0]["sample_id"] == "b"
    assert Path(data["config"]["index_dir"]).resolve() == (out / "index").resolve()

    # Повторный запуск с тем же output-dir подхватывает checkpoint и не падает
    assert mod.main() == 0
    ckpt = json.loads((out / "checkpoint.json").read_text(encoding="utf-8"))
    assert len(ckpt["results"]) == 1


def test_recover_cited_docs_from_bracket_numbers():
    spec = importlib.util.spec_from_file_location(
        "recalc_hist", ROOT / "scripts" / "recalculate_stage4_historical.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    chunks = ["doc_a#0", "doc_b#3", "doc_a#1"]
    assert module.recover_cited_docs("Верно [2] и ещё раз [2], плюс [1], вне диапазона [9].", chunks) == [
        "doc_b",
        "doc_a",
    ]
    assert module.recover_cited_docs("Ответ без ссылок.", chunks) == []


# ------------------------------------------- верификатор и счётчики Ollama (1.1.7)
@pytest.mark.parametrize(
    ("verdict", "rejects"),
    [
        ("SUPPORTED", False),
        ("supported", False),
        ("  SUPPORTED  ", False),
        ("SUPPORTED.", False),
        ("**SUPPORTED**", False),
        ("«SUPPORTED»", False),
        ('"SUPPORTED"', False),
        ("(SUPPORTED).", False),
        ("`SUPPORTED`", False),
        ("REJECT", True),
        ("reject", True),
        ("REJECT.", True),
        ("SUPPORTED, потому что всё верно", True),
        ("SUPPORTED — подтверждено контекстом", True),
        ("SUPPORTED.\nОтвет соответствует фрагменту [1].", True),
        ("SUPPORTED REJECT", True),
        ("", True),
        ("   ", True),
    ],
)
def test_verification_rejects_parser(verdict: str, rejects: bool):
    from techdoc_assistant.prompts import verification_rejects

    assert verification_rejects(verdict) is rejects


def _verifying_pipeline(offline_config: Config, sample_documents, verdict: str) -> RagPipeline:
    offline_config.answer.verification = True
    llm = FakeLLM()

    def responder(system: str, user: str) -> str:
        if "Проверяемый ответ:" in user:
            llm.last_metrics = {"eval_count": 3, "eval_duration": 100_000_000, "thinking_chars": 0}
            return verdict
        llm.last_metrics = {
            "eval_count": 42,
            "eval_duration": 3_000_000_000,
            "prompt_eval_count": 310,
            "total_duration": 4_000_000_000,
            "load_duration": 50_000_000,
            "thinking_chars": 17,
            "done_reason": "stop",
        }
        return "Код перегрева — E12 [1]."

    llm.responder = responder
    pipe = RagPipeline(offline_config, embedder=HashingEmbedder(), llm=llm)
    pipe.ingest_documents(sample_documents)
    return pipe


def test_verifier_verdict_and_metrics_propagate_to_sample_result(offline_config, sample_documents):
    pipe = _verifying_pipeline(offline_config, sample_documents, "**SUPPORTED.**")
    sample = EvalSample(
        id="t1",
        question="Какой код ошибки означает перегрев шпинделя?",
        reference_answer="Код E12",
        must_include=["E12"],
    )
    answer = pipe.ask(sample.question)
    assert not answer.refused and not answer.verification_rejected
    assert answer.verification_verdict == "**SUPPORTED.**"
    assert answer.llm_metrics["eval_count"] == 42
    assert answer.verification_metrics["eval_count"] == 3

    r = score_sample(sample, answer)
    assert r.verification_verdict == "**SUPPORTED.**"
    assert r.llm_metrics["eval_count"] == 42
    assert r.llm_metrics["thinking_chars"] == 17
    assert r.verification_metrics["eval_count"] == 3


def test_verifier_reject_keeps_raw_verdict_and_raw_answer(offline_config, sample_documents):
    pipe = _verifying_pipeline(offline_config, sample_documents, "REJECT: нет факта")
    answer = pipe.ask("Какой код ошибки означает перегрев шпинделя?")
    assert answer.refused and answer.verification_rejected
    assert answer.text == NO_ANSWER_MARKER
    assert answer.raw_answer == "Код перегрева — E12 [1]."
    assert answer.verification_verdict == "REJECT: нет факта"


def test_evaluate_resume_with_legacy_checkpoint_without_new_fields(offline_config, sample_documents, tmp_path):
    from techdoc_assistant.evaluation.runner import evaluate

    pipe = _verifying_pipeline(offline_config, sample_documents, "SUPPORTED.")
    samples = [
        EvalSample(
            id="t1",
            question="Какой код ошибки означает перегрев шпинделя?",
            reference_answer="Код E12",
            must_include=["E12"],
        ),
        EvalSample(
            id="t2",
            question="Какой код ошибки означает перегрев шпинделя?",
            reference_answer="Код E12",
            must_include=["E12"],
        ),
    ]
    ckpt = tmp_path / "ckpt.json"
    report1 = evaluate(pipe, samples, checkpoint_path=ckpt)
    assert report1.results[0].llm_metrics["eval_count"] == 42

    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    for row in saved["results"]:
        for key in ("verification_verdict", "llm_metrics", "verification_metrics"):
            del row[key]
        row["judge"] = {"faithfulness": 1.0, "completeness": 1.0, "unsupported_claims": [], "parsed": True}
    ckpt.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")

    report2 = evaluate(pipe, samples, judge=object(), checkpoint_path=ckpt, resume=True)
    assert len(report2.results) == 2
    for r in report2.results:
        assert r.verification_verdict == ""
        assert r.llm_metrics == {}
        assert r.verification_metrics == {}
        assert r.judge and r.judge["parsed"]
