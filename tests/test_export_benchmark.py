"""Офлайн-тесты сборки публикационного пакета LinuxCNC-RU-110 для Hugging Face / Zenodo."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "export_benchmark_package", ROOT / "scripts" / "export_benchmark_package.py"
)
assert spec and spec.loader
exp_mod = importlib.util.module_from_spec(spec)
sys.modules["export_benchmark_package"] = exp_mod
spec.loader.exec_module(exp_mod)


def test_build_package_creates_valid_hf_bundle(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out_dir = tmp_path / "linuxcnc-ru-110-v2"
    result = exp_mod.build_package(out_dir=out_dir, make_zip=True)
    assert result == tmp_path / "linuxcnc-ru-110-v2.zip" and result.is_file()

    full = [json.loads(line) for line in (out_dir / "data" / "linuxcnc_ru_110.jsonl").read_text(encoding="utf-8").splitlines() if line]
    dev = [json.loads(line) for line in (out_dir / "data" / "dev.jsonl").read_text(encoding="utf-8").splitlines() if line]
    holdout = [json.loads(line) for line in (out_dir / "data" / "holdout.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(full) == 110 and len(dev) == 55 and len(holdout) == 55
    assert all(r["split"] == "dev" for r in dev)
    assert all(r["split"] == "holdout" for r in holdout)
    assert sum(not r["answerable"] for r in full) == 16

    repo_holdout = [json.loads(line) for line in (ROOT / "data/eval/holdout.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert holdout == repo_holdout

    doc_out = out_dir / "documents" / "LinuxCNC_Getting_and_Running_10_pages.md"
    assert doc_out.is_file()
    assert doc_out.read_bytes() == (ROOT / "data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md").read_bytes().replace(b"\r\n", b"\n")

    for lic in ("BENCHMARK_LICENSE.md", "GFDL-1.1.txt", "README.md"):
        assert (out_dir / "LICENSES" / lic).is_file()

    # Все хеши SHA256SUMS.txt сходятся с файлами на диске.
    sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert len(sums_lines) == 8
    for line in sums_lines:
        sha, rel = line.split("  ", 1)
        target = out_dir / rel
        assert target.is_file(), rel
        assert hashlib.sha256(target.read_bytes()).hexdigest() == sha

    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\n")
    assert "license: other" in card
    # Hugging Face Hub отклоняет коммит, если license_name не slug вида [a-z0-9-.]+.
    m = re.search(r"^license_name:\s*(.+)$", card, flags=re.MULTILINE)
    assert m and re.fullmatch(r"[a-z0-9-.]+", m.group(1).strip())
    assert "- retrieval-qa" not in card
    assert "configs:" in card and "path: data/dev.jsonl" in card
    assert "is_refusal" in card and "v3" in card
    assert "GFDL-1.1-or-later" in card and "CC BY 4.0" in card
    # Среднего на 110 в карточке нет; dev и holdout приведены раздельно.
    assert "намеренно не приводится" in card

    with zipfile.ZipFile(result) as zf:
        assert zf.testzip() is None
        names = zf.namelist()
        assert all(name.startswith("linuxcnc-ru-110-v2/") for name in names)
        assert "linuxcnc-ru-110-v2/README.md" in names
        assert "linuxcnc-ru-110-v2/SHA256SUMS.txt" in names


def test_build_package_detects_corrupted_holdout(tmp_path: Path):
    bad_ds = tmp_path / "bad.jsonl"
    # Убираем один вопрос — валидатор или счётчик обязан отклонить сборку.
    lines = (ROOT / "data/eval/linuxcnc_ru_110.jsonl").read_text(encoding="utf-8").splitlines()
    bad_ds.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError):
        exp_mod.build_package(out_dir=tmp_path / "out_bad", dataset=bad_ds, make_zip=False)
    assert not (tmp_path / "out_bad").exists()


def _synthetic_pair(answerer: str, judge: str, must_include: float, faith: float) -> dict:
    return {
        "answerer": answerer,
        "judge": judge,
        "judge_unparsed": 0,
        "report_json": f"dev/pair_{answerer}/report.json",
        "summary": {
            "samples": 55,
            "answer/must_include": must_include,
            "answer/token_f1": 0.5123,
            "hallucination/trap_refusal_rate": 1.0,
            "hallucination/false_refusal_rate": 0.0851,
            "answer/answered_rate": 0.9149,
            "judge/faithfulness": faith,
            "judge/completeness": 0.9711,
        },
    }


def _synthetic_final_summary() -> dict:
    winner_4b = {
        "answerer": "qwen3.5:4b",
        "embedding": "bge-m3",
        "prompt_profile": "strict",
        "verification": False,
        "must_include": 0.8,
    }
    winner_9b = {
        "answerer": "qwen3.5:9b",
        "embedding": "qwen3-embedding:0.6b",
        "prompt_profile": "baseline",
        "verification": False,
        "must_include": 0.78,
    }
    row_reused = _synthetic_pair("qwen3.5:9b", "qwen3.5:27b", 0.771, 0.981)
    row_reused.update({
        "embedding": "qwen3-embedding:0.6b",
        "prompt_profile": "baseline",
        "verification": False,
        "reused_from": "reports/period1_baseline_2026_12_27",
        "source_label": "эталон 27.12",
    })
    row_fresh = _synthetic_pair("qwen3.5:4b", "qwen3.5:27b", 0.7461, 0.9636)
    row_fresh.update({
        "embedding": "bge-m3",
        "prompt_profile": "strict",
        "verification": False,
        "reused_from": None,
        "source_label": "свежий замер",
    })
    ref_4b = _synthetic_pair("qwen3.5:4b", "qwen3.5:27b", 0.773, 0.9509)
    ref_9b = _synthetic_pair("qwen3.5:9b", "qwen3.5:27b", 0.7695, 0.9818)
    return {
        "created_at": "2026-12-28 09:30:00",
        "package_version": "1.1.7",
        "selection_on_dev_sha256": "a" * 64,
        "selection_on_dev": {
            "rule_version": "period1-selection-v1",
            "answerers": {
                "qwen3.5:4b": {
                    "winner": winner_4b,
                    "gate_relaxed": False,
                    "reason": "выше must_include (0.8000 против 0.7900).",
                },
                "qwen3.5:9b": {
                    "winner": winner_9b,
                    "gate_relaxed": True,
                    "reason": "Единственный кандидат, прошедший гейты.",
                },
            },
        },
        "holdout_selected": [row_fresh, row_reused],
        "holdout_baseline_27_12_reference": [ref_4b, ref_9b],
        "gemma4": {
            "model": "gemma4:12b",
            "status": "ok",
            "answerer_rows": [_synthetic_pair("gemma4:12b", "qwen3.5:27b", 0.6123, 0.9123)],            "judge_rows": [
                {"answerer": "qwen3.5:4b", "judge": "gemma4:12b", "judge_unparsed": 1,
                 "summary": {"samples": 55, "judge/faithfulness": 0.8761, "judge/completeness": 0.9123}},
            ],
        },
        "stage3_grid": {
            "selection_criterion": "chunk_mrr",
            "best": {"chunk_size": 1200, "top_k": 5, "chunk_mrr": 0.8287, "chunk_recall": 0.9787, "mrr": 1.0},
        },
    }


def test_build_final_session_section_formats_real_fields(tmp_path: Path):
    summary = _synthetic_final_summary()
    manifest = {
        "selection_integrity_check": "passed (SHA-256 совпадает с записанным до старта holdout)",
        "selection_locked_at": "2026-12-28 07:05:00",
    }
    section = exp_mod.build_final_session_section(summary, session_manifest=manifest)
    assert section.startswith("## 7. Итоговый замер выбранных конфигураций периода 1 (2026-12-28, пакет кода 1.1.7 для замеров")
    assert "пакета датасета новее версией только добавляет готовые" in section
    assert "`" + "a" * 64 + "`" in section
    assert "passed (SHA-256" in section and "`2026-12-28 07:05:00`" in section
    assert "`period1-selection-v1`" in section
    # gate_relaxed отображается честно
    assert "смягчён (100% нет ни у одного)" in section and "trap_refusal = 1.0" in section
    # holdout выбранный и эталон разделены, идут парами по ответчику и имеют верные подписи
    h_lines = [ln for ln in section.splitlines() if ln.startswith("| `holdout` (")]
    assert len(h_lines) == 4
    assert h_lines[0].startswith("| `holdout` (выбранный) | `qwen3.5:4b`")
    assert h_lines[1].startswith("| `holdout` (эталон 27.12) | `qwen3.5:4b`")
    assert h_lines[2].startswith("| `holdout` (выбранный) | `qwen3.5:9b`")
    assert h_lines[3].startswith("| `holdout` (эталон 27.12) | `qwen3.5:9b`")
    for ref_ln in (h_lines[1], h_lines[3]):
        assert "`qwen3-embedding:0.6b` | baseline | эталон 27.12 (пересчёт is_refusal v3)" in ref_ln
        assert "свежий замер сеанса" not in ref_ln
    assert "переиспользован замер 27.12" in h_lines[2] and "свежий замер сеанса" in h_lines[0]
    # Проверяем, что числа берутся из переданного словаря (формат с точкой)
    assert "0.746" in section and "0.771" in section and "0.829" in section and "0.979" in section
    # gemma4: 55-1=54 разобранных из 55
    assert "54/55" in section and "0.876" in section and "0.612" in section
    assert "`chunk_size=1200`, `top_k=5`" in section


def test_build_package_with_final_session_renumbers_sections(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "FINAL_SUMMARY.json").write_text(
        json.dumps(_synthetic_final_summary(), ensure_ascii=False), encoding="utf-8"
    )
    manifest = {"selection_integrity_check": "passed"}
    (session_dir / "session_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "pkg_with"
    zip_path = exp_mod.build_package(out_dir=out_dir, final_session_dir=session_dir, make_zip=True)
    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "## 6. Базовые результаты" in card
    assert "## 7. Итоговый замер выбранных конфигураций периода 1" in card
    assert "## 8. Честные ограничения набора" in card
    assert "## 9. Лицензии и как ссылаться" in card
    assert "## 8. Лицензии" not in card and "## 7. Честные ограничения" not in card
    assert "намеренно не приводится" in card
    assert "110 вопросов усредн" not in card
    m = re.search(r"^license_name:\s*(.+)$", card, flags=re.MULTILINE)
    assert m and re.fullmatch(r"[a-z0-9-.]+", m.group(1).strip())
    assert "- retrieval-qa" not in card

    sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert len(sums_lines) == 8
    for line in sums_lines:
        sha, rel = line.split("  ", 1)
        assert hashlib.sha256((out_dir / rel).read_bytes()).hexdigest() == sha
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None

    # Без папки сеанса (или с --no-final-session) нумерация остаётся прежней.
    out_plain = tmp_path / "pkg_plain"
    exp_mod.build_package(out_dir=out_plain, final_session_dir=None, make_zip=False)
    plain_card = (out_plain / "README.md").read_text(encoding="utf-8")
    assert "## 7. Честные ограничения набора" in plain_card
    assert "## 8. Лицензии и как ссылаться" in plain_card
    assert "Итоговый замер выбранных конфигураций" not in plain_card


def test_build_final_session_section_skipped_and_partial_gemma4():
    summary = _synthetic_final_summary()
    summary["gemma4"] = {"model": "gemma4:12b", "status": "skipped_probe_failed", "probe_error": "probe timeout"}
    sec = exp_mod.build_final_session_section(summary)
    assert "Блок не выполнен: статус `skipped_probe_failed` (probe timeout)" in sec

    summary["gemma4"] = {
        "model": "gemma4:12b",
        "status": "partial",
        "answerer_rows": [],
        "judge_rows": [],
        "errors": ["gemma-судья для qwen3.5:4b: timeout", "gemma-судья для qwen3.5:9b: timeout"],
    }
    sec2 = exp_mod.build_final_session_section(summary)
    assert "`status = partial`" in sec2 and "gemma-судья для qwen3.5:4b: timeout; gemma-судья для qwen3.5:9b: timeout" in sec2

def test_build_final_session_section_on_real_session_report():
    session_dir = ROOT / "reports" / "period1_final_2026_12_27"
    summary = json.loads((session_dir / "FINAL_SUMMARY.json").read_text(encoding="utf-8"))
    manifest = json.loads((session_dir / "session_manifest.json").read_text(encoding="utf-8"))
    grid = json.loads((session_dir / "stage3_grid_dev" / "chunk_grid.json").read_text(encoding="utf-8"))
    section = exp_mod.build_final_session_section(summary, session_manifest=manifest, grid_report=grid)
    assert summary["selection_on_dev_sha256"] in section
    assert "passed (SHA-256" in section
    assert "None" not in section and "nan" not in section.lower()
    h_lines = [ln for ln in section.splitlines() if ln.startswith("| `holdout` (")]
    assert len(h_lines) == 4
    assert h_lines[0].startswith("| `holdout` (выбранный) | `qwen3.5:4b` | `bge-m3` | baseline | свежий замер сеанса")
    assert "| 0.780 |" in h_lines[0]
    assert h_lines[1].startswith("| `holdout` (эталон 27.12) | `qwen3.5:4b` | `qwen3-embedding:0.6b` | baseline | эталон 27.12")
    assert "| 0.801 |" in h_lines[1]
    assert h_lines[2].startswith("| `holdout` (выбранный) | `qwen3.5:9b` | `bge-m3` | strict | свежий замер сеанса")
    assert "| 0.787 |" in h_lines[2]
    assert h_lines[3].startswith("| `holdout` (эталон 27.12) | `qwen3.5:9b` | `qwen3-embedding:0.6b` | baseline | эталон 27.12")
    assert "| 0.759 |" in h_lines[3]
    assert "`chunk_size=1200`, `top_k=5`" in section
    assert "`bge-m3` | `baseline` | выключен | trap_refusal = 1.0" in section
    assert "`bge-m3` | `strict` | выключен | trap_refusal = 1.0" in section
    assert "`gemma4:12b` | `qwen3.5:27b` | 55 | 0.819" in section
    assert "`qwen3.5:9b` | `gemma4:12b` | 55 | 1.000" in section
