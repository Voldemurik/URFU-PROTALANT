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
