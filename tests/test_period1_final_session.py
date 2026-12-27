"""Офлайн-тесты скрипта итогового серверного сеанса периода 1 (без Ollama и GPU)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from techdoc_assistant.baselines import ExtractiveLLM
from techdoc_assistant.embeddings import HashingEmbedder
from techdoc_assistant.rag import RagPipeline

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mod = _load_script_module("run_period1_final_session", "run_period1_final_session.py")
stage3 = _load_script_module("run_stage3_experiments", "run_stage3_experiments.py")


def _cand(
    answerer: str = "qwen3.5:4b",
    embedding: str = "qwen3-embedding:0.6b",
    profile: str = "baseline",
    verification: bool = False,
    *,
    samples: int = 55,
    judge_unparsed: int = 0,
    must_include: float = 0.8,
    trap_refusal: float | None = 1.0,
    false_refusal: float | None = 0.0,
    comp_answered: float | None = 0.9,
) -> mod.CandidateScore:
    return mod.CandidateScore(
        embedding=embedding,
        prompt_profile=profile,
        verification=verification,
        answerer=answerer,
        judge="qwen3.5:27b",
        samples=samples,
        judge_unparsed=judge_unparsed,
        must_include=must_include,
        token_f1=0.5,
        trap_refusal=trap_refusal,
        false_refusal=false_refusal,
        answered_rate=1.0 - (false_refusal or 0.0),
        judge_faithfulness=0.95,
        judge_completeness_all=0.9,
        judge_completeness_answered=comp_answered,
        verification_rejected_rate=0.0 if verification else None,
        latency_mean_s=10.0,
        out_dir="dev/x/base",
        report_json="dev/x/base/pairs/p/report.json",
    )


def test_judge_gate_rejects_unparsed_or_incomplete_samples():
    bad_judge = _cand(must_include=0.99, judge_unparsed=1)
    good = _cand(must_include=0.80)
    sel = mod.select_winners([bad_judge, good], expected_samples=55)
    info = sel["answerers"]["qwen3.5:4b"]
    assert info["winner"]["must_include"] == 0.80
    assert info["after_judge_gate"] == 1
    assert info["rejected_by_gates"][0]["judge_unparsed"] == 1

    bad_n = _cand(must_include=0.99, samples=54)
    sel2 = mod.select_winners([bad_n, good], expected_samples=55)
    assert sel2["answerers"]["qwen3.5:4b"]["winner"]["must_include"] == 0.80

    with pytest.raises(RuntimeError, match="judge_unparsed == 0"):
        mod.select_winners([bad_judge, bad_n], expected_samples=55)


def test_trap_gate_and_relaxed_fallback():
    high_facts_fewer_traps = _cand(must_include=0.95, trap_refusal=7 / 8, embedding="bge-m3")
    all_traps = _cand(must_include=0.75, trap_refusal=1.0)
    sel = mod.select_winners([high_facts_fewer_traps, all_traps], expected_samples=55)
    info = sel["answerers"]["qwen3.5:4b"]
    assert info["gate_relaxed"] is False
    assert info["winner"]["trap_refusal"] == 1.0
    assert info["winner"]["embedding"] == "qwen3-embedding:0.6b"

    other = _cand(must_include=0.88, trap_refusal=6 / 8, embedding="bge-m3")
    sel_relaxed = mod.select_winners([high_facts_fewer_traps, other], expected_samples=55)
    info_r = sel_relaxed["answerers"]["qwen3.5:4b"]
    assert info_r["gate_relaxed"] is True
    assert info_r["winner"]["must_include"] == pytest.approx(0.95)
    assert info_r["after_trap_gate"] == 2


def test_tiebreakers_order():
    # 1) false_refusal
    a = _cand(must_include=0.8, false_refusal=0.02)
    b = _cand(must_include=0.8, false_refusal=0.04, embedding="bge-m3")
    # 2) completeness по написанным (у 'b' false_refusal хуже — проверим отдельно ниже)
    assert mod.select_winners([a, b])["answerers"]["qwen3.5:4b"]["winner"]["false_refusal"] == 0.02

    c1 = _cand(must_include=0.8, false_refusal=0.02, comp_answered=0.91)
    c2 = _cand(must_include=0.8, false_refusal=0.02, comp_answered=0.95, embedding="bge-m3")
    w_comp = mod.select_winners([c1, c2])["answerers"]["qwen3.5:4b"]["winner"]
    assert w_comp["judge_completeness_answered"] == 0.95

    # 3) простота профиля: baseline < strict < strict+verification при равных метриках
    v_base = _cand(profile="baseline", verification=False)
    v_strict = _cand(profile="strict", verification=False)
    v_ver = _cand(profile="strict", verification=True)
    w_simple = mod.select_winners([v_ver, v_strict, v_base])["answerers"]["qwen3.5:4b"]["winner"]
    assert w_simple["prompt_profile"] == "baseline" and w_simple["verification"] is False

    w_strict = mod.select_winners([v_ver, v_strict])["answerers"]["qwen3.5:4b"]["winner"]
    assert w_strict["prompt_profile"] == "strict" and w_strict["verification"] is False

    # 4) при равенстве предпочтение дефолтному эмбеддеру (qwen3-embedding:0.6b)
    w_emb = mod.select_winners([v_base, _cand(embedding="bge-m3")])["answerers"]["qwen3.5:4b"]["winner"]
    assert w_emb["embedding"] == "qwen3-embedding:0.6b"


def test_selection_is_deterministic_without_timestamps(tmp_path: Path):
    candidates = [_cand(), _cand(embedding="bge-m3", must_include=0.81), _cand(profile="strict", must_include=0.85)]
    s1 = mod.select_winners(candidates)
    s2 = mod.select_winners(list(reversed(candidates)))
    # Порядок «ranking» у разных кандидатов может отличаться только при полных ничьих с разными именами;
    # здесь победитель один и тот же, и JSON сериализуется одинаково.
    assert s1["answerers"]["qwen3.5:4b"]["winner"] == s2["answerers"]["qwen3.5:4b"]["winner"]
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    mod._write_json(p1, s1)
    mod._write_json(p2, s2)
    assert mod._sha256_file(p1) == mod._sha256_file(p2)


def test_is_default_baseline():
    assert mod.is_default_baseline(
        {"embedding": "qwen3-embedding:0.6b", "prompt_profile": "baseline", "verification": False}
    )
    assert not mod.is_default_baseline(
        {"embedding": "bge-m3", "prompt_profile": "baseline", "verification": False}
    )
    assert not mod.is_default_baseline(
        {"embedding": "qwen3-embedding:0.6b", "prompt_profile": "strict", "verification": False}
    )
    assert not mod.is_default_baseline(
        {"embedding": "qwen3-embedding:0.6b", "prompt_profile": "baseline", "verification": True}
    )


def test_dry_run_prints_plan_and_creates_no_files(tmp_path: Path, capsys):
    target = tmp_path / "never_created"
    code = mod.main(["--dry-run", "--output-dir", str(target)])
    assert code == 0
    assert not target.exists()
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert "run_server_matrix.py" in out
    assert "run_stage3_experiments.py" in out
    assert "--split dev" in out
    assert "hallucination/trap_refusal_rate" in out
    assert "Правило выбора победителя на `dev`" in out
    assert "holdout.jsonl" in out


def test_load_repo_baseline_holdout_real_repo(monkeypatch):
    monkeypatch.chdir(ROOT)
    ref = mod.load_repo_baseline_holdout("qwen3.5:27b")
    assert set(ref) == {"qwen3.5:4b", "qwen3.5:9b"}
    r4 = ref["qwen3.5:4b"]
    r9 = ref["qwen3.5:9b"]
    assert r4["judge_unparsed"] == 0 and r9["judge_unparsed"] == 0
    assert r4["summary"]["hallucination/false_refusal_rate"] == 0.0
    assert r9["summary"]["hallucination/false_refusal_rate"] == pytest.approx(3 / 47)
    assert r4["summary"]["hallucination/trap_refusal_rate"] == 1.0
    assert r4["summary"]["hallucination/trap_refusal_rate"] == r9["summary"]["hallucination/trap_refusal_rate"]
    assert Path(r4["report_json"]).is_file()


def test_load_repo_baseline_holdout_detects_sha_tampering(tmp_path: Path):
    fake_report = tmp_path / "report.json"
    fake_report.write_text('{"results": []}', encoding="utf-8")
    payload = {
        "pairs": [
            {
                "answerer": "qwen3.5:4b",
                "judge": "qwen3.5:27b",
                "summary": {"samples": 55},
                "judge_unparsed": 0,
                "source_report_json": "report.json",
                "source_report_sha256": "0" * 64,
            }
        ]
    }
    (tmp_path / "summary_is_refusal_v3.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256"):
        mod.load_repo_baseline_holdout("qwen3.5:27b", base_dir=tmp_path)


def test_find_pair_row_resolves_relative_report_json(tmp_path: Path):
    pair_dir = tmp_path / "cell" / "pairs" / "p1"
    pair_dir.mkdir(parents=True)
    (pair_dir / "report.json").write_text('{"results": []}', encoding="utf-8")
    row = {
        "answerer": "qwen3.5:4b",
        "judge": "qwen3.5:27b",
        "summary": {"samples": 55},
        "report_json": str(Path("pairs") / "p1" / "report.json"),
    }
    (tmp_path / "cell" / "summary.json").write_text(json.dumps({"pairs": [row]}), encoding="utf-8")
    found = mod._find_pair_row(tmp_path / "cell", "qwen3.5:4b", "qwen3.5:27b")
    assert Path(found["report_json"]).is_file()


def test_stage3_grid_split_filter_offline(tmp_path: Path, monkeypatch):
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Раздел\n\nКод ошибки E12 означает перегрев шпинделя и требует остановки. "
        "Остужать шпиндель нужно не менее 20 минут при открытой крышке.\n\n"
        "Пароль доступа оператора записан на шильдике электрошкафа слева.\n",
        encoding="utf-8",
    )
    rows = [
        {"id": "d1", "question": "Что означает код ошибки E12?", "reference_answer": "перегрев шпинделя", "relevant_docs": ["doc.md"], "relevant_chunks": ["Код ошибки E12 означает перегрев шпинделя"], "must_include": ["E12"], "answerable": True, "split": "dev"},
        {"id": "d2", "question": "Сколько минут остужать шпиндель?", "reference_answer": "20 минут", "relevant_docs": ["doc.md"], "relevant_chunks": ["Остужать шпиндель нужно не менее 20 минут"], "must_include": ["20"], "answerable": True, "split": "dev"},
        {"id": "dt", "question": "Какой IP у шлюза?", "answerable": False, "split": "dev"},
        {"id": "h1", "question": "Где записан пароль оператора?", "reference_answer": "на шильдике", "relevant_docs": ["doc.md"], "relevant_chunks": ["Пароль доступа оператора записан на шильдике"], "must_include": ["шильдике"], "answerable": True, "split": "holdout"},
    ]
    ds = tmp_path / "ds.jsonl"
    ds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    ns = argparse.Namespace(dataset=str(ds), split="dev")
    dev_answerable = stage3._answerable_samples(ns)
    assert [s.id for s in dev_answerable] == ["d1", "d2"]
    ns_h = argparse.Namespace(dataset=str(ds), split="holdout")
    assert [s.id for s in stage3._answerable_samples(ns_h)] == ["h1"]
    ns_all = argparse.Namespace(dataset=str(ds), split=None)
    assert len(stage3._answerable_samples(ns_all)) == 3

    def fake_pipeline(cfg, llm=None):
        return RagPipeline(cfg, embedder=HashingEmbedder(), llm=llm or ExtractiveLLM())

    monkeypatch.setattr(stage3, "RagPipeline", fake_pipeline)
    out = tmp_path / "grid_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_stage3_experiments.py",
            "grid",
            str(doc),
            str(ds),
            "--split",
            "dev",
            "--chunk-sizes",
            "400",
            "700",
            "--top-k",
            "1",
            "3",
            "--output-dir",
            str(out),
        ],
    )
    assert stage3.main() == 0
    saved = json.loads((out / "chunk_grid.json").read_text(encoding="utf-8"))
    assert saved["split"] == "dev"
    assert saved["answerable_samples"] == 2
    assert len(saved["results"]) == 4
    assert "chunk_mrr" in saved["selection_criterion"]
    assert saved["best"]["chunk_mrr"] == max(r["chunk_mrr"] for r in saved["results"])
    assert "Config по умолчанию сетка автоматически не меняет" in saved["note"]
