#!/usr/bin/env python3
"""Единый серверный сеанс закрытия периода 1 (этапы 3.4 и 4.1–4.5) на GPU под Ollama.

Что делает скрипт (строго в этом порядке):
1. Предстартовая проверка Ollama и обязательных моделей (`qwen3-embedding:0.6b`, `bge-m3`,
   `qwen3.5:4b`, `qwen3.5:9b` и судья, по умолчанию `qwen3.5:27b`).
2. Шаг 3.4: перепрогон исправленной сетки `chunk_size/top_k` **только на `dev`** (без LLM,
   только поиск). Дефолты `Config` автоматически НЕ меняются.
3. Шаги 4.1–4.3 (полное факторное пересечение 2×3 на `dev`, 55 вопросов):
   эмбеддеры `qwen3-embedding:0.6b` и `bge-m3` × режимы `baseline`, `strict` (без верификатора),
   `strict + verification`. Ответчики `qwen3.5:4b` и `qwen3.5:9b`, единый независимый судья
   (по умолчанию `qwen3.5:27b`). У каждой ячейки свой `--output-dir` (никакого смешения
   строк `summary.json` разных профилей).
4. Выбор победителя для каждого ответчика СТРОГО по заранее объявленному правилу на `dev`
   (функция `select_winners`). Результат пишется в `selection_on_dev.json` (детерминированный,
   без временных меток), для него считается SHA-256, и он записывается в журнал и манифест
   **ДО первого обращения к новым прогонам на `holdout`**.
5. Шаг 4.5: однократный контрольный замер на `holdout` (55 вопросов, `data/eval/holdout.jsonl`)
   ТОЛЬКО выбранных конфигураций `4b` и `9b`. Если победила базовая конфигурация
   (`baseline`, `qwen3-embedding:0.6b`, без верификатора), новый прогон не делается — берётся
   уже измеренный 27.12.2026 результат с независимым судьёй и пересчётом `is_refusal` v3
   (`reports/server_matrix_2026_12_27/holdout/summary_is_refusal_v3.json`) с проверкой SHA-256
   исходного `report.json`. Среднее на 110 вопросов нигде не считается.
6. Дополнительно (после сохранения `holdout`, поэтому ошибка `gemma4` не может сорвать основной
   результат): прогон `gemma4:12b` — (а) как ответчик на `dev` с судьёй `27b` и (б) как
   кросс-семейный судья уже готовых ответов `4b`/`9b` ячейки `baseline`. Перед этим идёт
   короткая проба: если модель недоступна, падает или выдаёт неразбираемый JSON вердикта,
   шаг `gemma4` пропускается с записью причины в манифест, остальные итоги уже сохранены.
7. Итоговые файлы в корне `--output-dir`: `FINAL_SUMMARY.json`, `final_summary.csv`,
   `SESSION_REPORT.md`, `selection_on_dev.json/.md`, `session_manifest.json`, `session.log`
   и `SHA256SUMS.txt`.

Продолжение после обрыва: повторите ту же команду БЕЗ `--fresh` — чекпоинты `ckpt.json`
и уже записанный `selection_on_dev.json` сохраняются, готовые ответы/вердикты не пересчитываются.

Проверка плана без сервера и Ollama (ничего не создаёт и не запускает):
    python scripts/run_period1_final_session.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from techdoc_assistant import __version__
from techdoc_assistant.config import Config
from techdoc_assistant.documents import Chunk
from techdoc_assistant.evaluation.dataset import EvalSample, load_dataset
from techdoc_assistant.evaluation.judge import LLMJudge
from techdoc_assistant.evaluation.runner import evaluate
from techdoc_assistant.llm import OllamaLLM
from techdoc_assistant.ollama_client import OllamaClient, OllamaError
from techdoc_assistant.rag import RagPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENT = "data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md"
DEV_DATASET = "data/eval/linuxcnc_ru_110.jsonl"
HOLDOUT_DATASET = "data/eval/holdout.jsonl"
BASELINE_HOLDOUT_DIR = Path("reports/server_matrix_2026_12_27/holdout")

DEFAULT_EMBEDDING = "qwen3-embedding:0.6b"
DEFAULT_EMBEDDINGS = (DEFAULT_EMBEDDING, "bge-m3")
DEFAULT_ANSWERERS = ("qwen3.5:4b", "qwen3.5:9b")
DEFAULT_JUDGE = "qwen3.5:27b"
DEFAULT_GEMMA = "gemma4:12b"

# (slug каталога, prompt_profile, verification)
PROFILES = (
    ("baseline", "baseline", False),
    ("strict", "strict", False),
    ("strict_verification", "strict", True),
)

RULE_VERSION = "period1-dev-selection-v1 (объявлено 27.12.2026, в коде тега v1.1.7 до старта holdout)"

SELECTION_RULE_TEXT = """Правило выбора победителя на `dev` (задано заранее в коде, до прогонов `holdout` выбранных конфигураций):

Для каждого ответчика (`qwen3.5:4b` и `qwen3.5:9b`) рассматриваются только его 6 кандидатов полного
факторного пересечения 2 эмбеддингов (`qwen3-embedding:0.6b`, `bge-m3`) × 3 режимов (`baseline`,
`strict` без верификатора, `strict + verification`) при одном независимом судье (`qwen3.5:27b`):

1. **Гейт полноты и судьи:** остаются только строки с ровно 55 вопросами и `judge_unparsed == 0`
   (все 55 вердиктов судьи разобраны). Если таких нет ни у одного кандидата ответчика — скрипт
   останавливается с ошибкой (нельзя выбирать конфигурацию по сломанной оценке судьи).
2. **Гейт ловушек:** остаются кандидаты с `hallucination/trap_refusal_rate == 1.0` (8 из 8 ловушек
   `dev`). Если таких нет, `gate_relaxed = true` — остаются все кандидаты из п. 1, а доля отражённых
   ловушек становится первым критерием сортировки (максимум ловушек), и это явно пишется в отчёте.
3. **Главный критерий качества:** максимум `answer/must_include` (доля обязательных фактов в ответе,
   среднее по всем 47 отвечаемым вопросам `dev`, включая ложные отказы как 0).
4. **Тай-брейк 1:** меньшая доля ложных отказов `hallucination/false_refusal_rate`.
5. **Тай-брейк 2:** большая полнота судьи `completeness` **по написанным ответам** (строки
   `answerable` и `not refused` с разобранным вердиктом судьи — считается напрямую из `report.json`).
6. **Тай-брейк простоты и стабильности:** более простой режим (`baseline` < `strict` <
   `strict + verification`), затем стандартный эмбеддер `qwen3-embedding:0.6b` (дефолт проекта не
   меняется без выигрыша). Последний технический tie-break — лексикографический порядок имён,
   чтобы результат не зависел от порядка словарей.

На `holdout` выбранные для `4b` и `9b` конфигурации запускаются **по одному разу каждая** (не более
двух конфигураций, без перебора на `holdout`). Если выбранный вариант совпадает с базовым
(`baseline` + `qwen3-embedding:0.6b` + без верификатора), используется уже измеренный 27.12.2026
результат той же конфигурации и того же судьи (`summary_is_refusal_v3.json`, отказы `is_refusal` v3).
Метрики `dev` и `holdout` никогда не усредняются в одно число."""


@dataclass(frozen=True)
class CandidateScore:
    embedding: str
    prompt_profile: str
    verification: bool
    answerer: str
    judge: str
    samples: int
    judge_unparsed: int
    must_include: float
    token_f1: float
    trap_refusal: float | None
    false_refusal: float | None
    answered_rate: float | None
    judge_faithfulness: float | None
    judge_completeness_all: float | None
    judge_completeness_answered: float | None
    verification_rejected_rate: float | None
    latency_mean_s: float
    out_dir: str  # путь относительно корня сессии (переносимо между машинами)
    report_json: str  # путь относительно корня сессии


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _opt_float(summary: dict[str, Any], key: str) -> float | None:
    val = summary.get(key)
    return float(val) if val is not None else None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def profile_simplicity_rank(prompt_profile: str, verification: bool) -> int:
    if prompt_profile == "baseline" and not verification:
        return 0
    if prompt_profile == "strict" and not verification:
        return 1
    if prompt_profile == "strict" and verification:
        return 2
    return 3


def rank_key(c: CandidateScore, default_embedding: str) -> tuple[Any, ...]:
    """Кортеж для ``min`` (меньше = лучше) — шаги 3–6 правила выбора."""
    return (
        -round(c.trap_refusal if c.trap_refusal is not None else 0.0, 9),  # макс. отражённых ловушек
        round(-c.must_include, 9),  # макс. must_include
        round(c.false_refusal if c.false_refusal is not None else 1.0, 9),  # мин. false_refusal
        -round(c.judge_completeness_answered or 0.0, 9),  # макс. полноты судьи по написанным
        profile_simplicity_rank(c.prompt_profile, c.verification),
        0 if c.embedding == default_embedding else 1,
        (c.embedding, c.prompt_profile, int(c.verification)),
    )


def _explain_advantage(winner: CandidateScore, runner_up: CandidateScore | None, default_embedding: str) -> str:
    if runner_up is None:
        return "Единственный кандидат, прошедший гейты."
    rw, rr = rank_key(winner, default_embedding), rank_key(runner_up, default_embedding)
    labels = [
        f"больше отражено ловушек ({winner.trap_refusal} против {runner_up.trap_refusal})",
        f"выше must_include ({winner.must_include:.4f} против {runner_up.must_include:.4f})",
        f"ниже false_refusal ({winner.false_refusal} против {runner_up.false_refusal})",
        "выше completeness судьи по написанным ответам",
        "проще режим (меньше дополнительных ограничений/вызовов)",
        f"стандартный эмбеддер по умолчанию ({default_embedding})",
        "лексикографический порядок (полное равенство метрик)",
    ]
    for idx, (a, b) in enumerate(zip(rw, rr, strict=True)):
        if a != b:
            return "Опередил ближайшего конкурента за счёт: " + labels[idx] + "."
    return "Полное совпадение критериев с остальными."


def select_winners(
    candidates: list[CandidateScore],
    *,
    default_embedding: str = DEFAULT_EMBEDDING,
    expected_samples: int = 55,
) -> dict[str, Any]:
    """Чистая функция предобъявленного выбора победителей на `dev` (без Ollama и сети)."""
    answerers = list(dict.fromkeys(c.answerer for c in candidates))
    result: dict[str, Any] = {
        "rule_version": RULE_VERSION,
        "rule_text": SELECTION_RULE_TEXT,
        "default_embedding": default_embedding,
        "expected_samples": expected_samples,
        "answerers": {},
    }
    for answerer in answerers:
        group = [c for c in candidates if c.answerer == answerer]
        valid = [c for c in group if c.samples == expected_samples and c.judge_unparsed == 0]
        if not valid:
            raise RuntimeError(
                f"Выбор на dev остановлен для {answerer}: ни у одного кандидата нет "
                f"{expected_samples} строк с judge_unparsed == 0. Проверьте судью до holdout."
            )
        perfect_traps = [
            c for c in valid if c.trap_refusal is not None and abs(c.trap_refusal - 1.0) < 1e-9
        ]
        gate_relaxed = not perfect_traps
        pool = perfect_traps or valid
        ranked = sorted(pool, key=lambda c: rank_key(c, default_embedding))
        winner = ranked[0]
        runner_up = ranked[1] if len(ranked) > 1 else None
        result["answerers"][answerer] = {
            "winner": asdict(winner),
            "gate_relaxed": gate_relaxed,
            "total_candidates": len(group),
            "after_judge_gate": len(valid),
            "after_trap_gate": len(pool),
            "reason": _explain_advantage(winner, runner_up, default_embedding),
            "ranking": [
                {"rank": i + 1, "is_winner": i == 0, **asdict(c)}
                for i, c in enumerate(ranked)
            ],
            "rejected_by_gates": [
                asdict(c) for c in group if c not in pool
            ],
        }
    return result


def is_default_baseline(config_dict: dict[str, Any], default_embedding: str = DEFAULT_EMBEDDING) -> bool:
    return (
        config_dict.get("embedding") == default_embedding
        and config_dict.get("prompt_profile") == "baseline"
        and config_dict.get("verification") is False
    )


def select_eval_samples(dataset: str | Path, split: str, limit: int | None = None) -> list[EvalSample]:
    samples = [s for s in load_dataset(dataset) if s.split == split]
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError(f"Пустой список вопросов {dataset} для split={split!r}")
    return samples


def ensure_models(client: OllamaClient, models: list[str]) -> None:
    if not client.is_available():
        raise RuntimeError("Ollama недоступна по адресу конфига — проверьте, что запущен `ollama serve`.")
    installed = set(client.list_models())
    missing: list[str] = []
    for name in dict.fromkeys(models):
        wanted = name if ":" in name else f"{name}:latest"
        if wanted not in installed and name not in installed:
            missing.append(name)
    if missing:
        pulls = "\n".join(f"  ollama pull {m}" for m in missing)
        raise RuntimeError("В Ollama не найдены обязательные модели:\n" + pulls)


def _resolve_report_path(raw_path: str, fallback_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p.resolve()
    candidate = (fallback_dir / p).resolve()
    if candidate.is_file():
        return candidate
    by_name = list(fallback_dir.glob(f"**/{p.name}"))
    if by_name:
        return by_name[0].resolve()
    raise FileNotFoundError(f"Не найден report.json ({raw_path}), искали также в {fallback_dir}")


def load_candidate_from_cell(
    cell_dir: Path,
    *,
    session_root: Path,
    answerer: str,
    judge_model: str,
    embedding: str,
    prompt_profile: str,
    verification: bool,
) -> CandidateScore:
    summary_data = json.loads((cell_dir / "summary.json").read_text(encoding="utf-8"))
    entries = [
        row for row in summary_data.get("pairs", [])
        if row.get("answerer") == answerer and row.get("judge") == judge_model
    ]
    if not entries:
        raise ValueError(f"В {cell_dir / 'summary.json'} нет связки {answerer} → {judge_model}")
    entry = entries[0]
    report_path = _resolve_report_path(str(entry["report_json"]), cell_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    results = report.get("results", [])
    unparsed = sum(1 for r in results if not (r.get("judge") and r.get("judge", {}).get("parsed")))
    comp_answered = [
        float(r["judge"]["completeness"])
        for r in results
        if r.get("answerable") and not r.get("refused") and r.get("judge") and r["judge"].get("parsed")
    ]
    s = entry["summary"]
    return CandidateScore(
        embedding=embedding,
        prompt_profile=prompt_profile,
        verification=verification,
        answerer=answerer,
        judge=judge_model,
        samples=int(s.get("samples", len(results))),
        judge_unparsed=unparsed,
        must_include=float(s.get("answer/must_include", 0.0)),
        token_f1=float(s.get("answer/token_f1", 0.0)),
        trap_refusal=_opt_float(s, "hallucination/trap_refusal_rate"),
        false_refusal=_opt_float(s, "hallucination/false_refusal_rate"),
        answered_rate=_opt_float(s, "answer/answered_rate"),
        judge_faithfulness=_opt_float(s, "judge/faithfulness"),
        judge_completeness_all=_opt_float(s, "judge/completeness"),
        judge_completeness_answered=_mean(comp_answered),
        verification_rejected_rate=_opt_float(s, "verification/rejected_rate"),
        latency_mean_s=float(s.get("latency/mean_s", 0.0)),
        out_dir=cell_dir.relative_to(session_root).as_posix(),
        report_json=report_path.relative_to(session_root).as_posix(),
    )


def load_repo_baseline_holdout(
    judge_model: str, base_dir: Path = BASELINE_HOLDOUT_DIR
) -> dict[str, dict[str, Any]]:
    """Прочитать замер baseline на holdout от 27.12.2026 (предпочтительно с пересчётом is_refusal v3)."""
    v3_path = base_dir / "summary_is_refusal_v3.json"
    out: dict[str, dict[str, Any]] = {}
    if v3_path.is_file():
        data = json.loads(v3_path.read_text(encoding="utf-8"))
        for pair in data.get("pairs", []):
            if pair.get("judge") != judge_model:
                continue
            rel_report = Path(pair["source_report_json"])
            report_path = rel_report if rel_report.is_absolute() else base_dir / rel_report
            expected_sha = pair.get("source_report_sha256")
            if expected_sha:
                if not report_path.is_file():
                    raise FileNotFoundError(f"Нет исходного отчёта baseline: {report_path}")
                actual_sha = _sha256_file(report_path)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 исходного отчёта {report_path} не совпал с записанным в v3 "
                        f"({actual_sha[:12]} != {expected_sha[:12]}) — нельзя переиспользовать без проверки"
                    )
            out[pair["answerer"]] = {
                "answerer": pair["answerer"],
                "judge": pair["judge"],
                "summary": pair["summary"],
                "judge_unparsed": pair.get("judge_unparsed", 0),
                "report_json": report_path.resolve().as_posix(),
                "source_label": "27.12.2026 baseline (пересчёт is_refusal v3, отчёт проверен по SHA-256)",
            }
        if out:
            return out
    summary_json = base_dir / "summary.json"
    if summary_json.is_file():
        data = json.loads(summary_json.read_text(encoding="utf-8"))
        for pair in data.get("pairs", []):
            if pair.get("judge") == judge_model:
                report_path = _resolve_report_path(str(pair["report_json"]), base_dir)
                out[pair["answerer"]] = {
                    "answerer": pair["answerer"],
                    "judge": pair["judge"],
                    "summary": pair["summary"],
                    "judge_unparsed": pair.get("judge_unparsed", 0),
                    "report_json": report_path.as_posix(),
                    "source_label": "27.12.2026 baseline (summary.json)",
                }
    return out


class SessionLog:
    def __init__(self, path: Path, echo: bool = True):
        self.path = path
        self.echo = echo
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8", buffering=1)

    def line(self, text: str = "") -> None:
        stamp = time.strftime("%H:%M:%S")
        self._fh.write(f"[{stamp}] {text}\n" if text else "\n")
        if self.echo:
            print(f"[{stamp}] {text}" if text else "", flush=True)

    def raw(self, text: str) -> None:
        self._fh.write(text)
        if self.echo:
            print(text, end="", flush=True)

    def close(self) -> None:
        self._fh.close()


class SessionRunner:
    def __init__(self, root: Path, fresh: bool = False):
        self.root = root
        self.fresh = fresh
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = SessionLog(self.root / "session.log")
        self.manifest_path = self.root / "session_manifest.json"
        if self.manifest_path.is_file() and not fresh:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.manifest["status"] = "running"
        else:
            self.manifest = {
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "started_ts": time.time(),
                "package_version": __version__,
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "status": "running",
                "steps": [],
            }
        self._save_manifest()

    def _save_manifest(self) -> None:
        _write_json(self.manifest_path, self.manifest)

    def run_step(self, name: str, cmd: list[str], *, fatal: bool = True) -> int:
        self.log.line(f"=== НАЧАЛО ШАГА: {name} ===")
        self.log.line("Команда: " + subprocess.list2cmdline(cmd))
        entry: dict[str, Any] = {
            "name": name,
            "cmd": cmd,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "started_ts": time.time(),
            "status": "running",
        }
        self.manifest.setdefault("steps", []).append(entry)
        self._save_manifest()
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.log.raw(line)
            code = proc.wait()
        except BaseException:
            proc.kill()
            entry["status"] = "interrupted"
            entry["finished_ts"] = time.time()
            entry["duration_s"] = round(entry["finished_ts"] - entry["started_ts"], 2)
            self._save_manifest()
            raise
        entry["exit_code"] = code
        entry["finished_ts"] = time.time()
        entry["duration_s"] = round(entry["finished_ts"] - entry["started_ts"], 2)
        entry["status"] = "ok" if code == 0 else "failed"
        self._save_manifest()
        self.log.line(
            f"=== КОНЕЦ ШАГА: {name} — exit={code}, длительность {entry['duration_s'] / 60:.2f} мин ==="
        )
        if fatal and code != 0:
            raise RuntimeError(f"Шаг {name!r} завершился с кодом {code} — см. session.log")
        return code

    def finish(self, status: str = "completed") -> None:
        self.manifest["status"] = status
        self.manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.manifest["finished_ts"] = time.time()
        self.manifest["total_duration_s"] = round(
            self.manifest["finished_ts"] - self.manifest["started_ts"], 2
        )
        self._save_manifest()


def _matrix_cmd(
    *,
    pairs: list[str],
    dataset: str,
    split: str | None,
    config: str,
    embedding: str,
    prompt_profile: str,
    verification: bool,
    output_dir: Path,
    limit: int | None = None,
    fresh: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/run_server_matrix.py",
        "--pairs",
        *pairs,
        "--dataset",
        dataset,
        "--config",
        config,
        "--embedding-model",
        embedding,
        "--prompt-profile",
        prompt_profile,
        "--verification" if verification else "--no-verification",
        "--output-dir",
        str(output_dir),
    ]
    if split:
        cmd += ["--split", split]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if fresh:
        cmd.append("--fresh")
    return cmd


def _find_pair_row(out_dir: Path, answerer: str, judge_model: str) -> dict[str, Any]:
    data = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    for row in data.get("pairs", []):
        if row.get("answerer") == answerer and row.get("judge") == judge_model:
            resolved = dict(row)
            resolved["report_json"] = str(_resolve_report_path(str(row["report_json"]), out_dir))
            return resolved
    raise ValueError(f"В {out_dir / 'summary.json'} нет связки {answerer} → {judge_model}")


def _row_report_results(row: dict[str, Any], fallback_dir: Path) -> list[dict[str, Any]]:
    path = _resolve_report_path(str(row["report_json"]), fallback_dir)
    return json.loads(path.read_text(encoding="utf-8")).get("results", [])


def _judge_unparsed_from_results(results: list[dict[str, Any]]) -> int:
    return sum(1 for r in results if not (r.get("judge") and r.get("judge", {}).get("parsed")))


def _judge_completeness_answered(results: list[dict[str, Any]]) -> float | None:
    return _mean([
        float(r["judge"]["completeness"])
        for r in results
        if r.get("answerable") and not r.get("refused") and r.get("judge") and r["judge"].get("parsed")
    ])


def _probe_gemma(
    client: OllamaClient, cfg_base: Config, gemma_model: str, cell1_row: dict[str, Any], cell1_dir: Path
) -> str:
    """Короткая проверка `gemma4` как ответчика и как судьи. Возвращает '' при успехе, иначе причину отказа."""
    try:
        client.chat(
            gemma_model,
            [{"role": "user", "content": "Ответь одним числом: сколько будет 2+2?"}],
            temperature=0.0,
            num_ctx=1024,
            max_tokens=32,
            think=False,
        )
    except Exception as exc:  # noqa: BLE001 - проба должна ловить любые ошибки загрузки/инференса
        return f"gemma4 не ответила на пробу генерации: {exc}"

    ckpt_path = _resolve_report_path(str(cell1_row["report_json"]), cell1_dir).with_name("ckpt.json")
    if not ckpt_path.is_file():
        return f"Не найден чекпоинт {ckpt_path} для пробы gemma4-судьи"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    samples = select_eval_samples(DEV_DATASET, "dev", limit=None)
    by_id = {s.id: s for s in samples}
    results_by_id = {r["sample_id"]: r for r in ckpt["results"]}
    contexts_by_id = ckpt.get("contexts") or {}
    jcfg = replace(cfg_base.llm, model=gemma_model)
    judge = LLMJudge(OllamaLLM(client, jcfg))
    checked = 0
    for sid, _question in ckpt["items"]:
        if sid not in by_id or sid not in results_by_id or sid not in contexts_by_id:
            continue
        chunks = [Chunk.from_dict(c) for c in contexts_by_id[sid]]
        try:
            verdict = judge.judge(
                by_id[sid].question, chunks, by_id[sid].reference_answer, results_by_id[sid]["answer"]
            )
        except Exception as exc:  # noqa: BLE001
            return f"Ошибка вызова gemma4 как судьи: {exc}"
        if not verdict.parsed:
            return f"gemma4-судья вернула неразбираемый JSON на пробе (первые 120 символов: {verdict.raw[:120]!r})"
        checked += 1
        if checked >= 2:
            break
    if checked == 0:
        return "Не нашлось ни одной сохранённой строки для пробы gemma4-судьи"
    return ""


def _run_gemma_cross_judge(
    *,
    client: OllamaClient,
    cell1_row: dict[str, Any],
    cell1_dir: Path,
    answerer: str,
    gemma_model: str,
    dest_dir: Path,
    samples: list[EvalSample],
    fresh: bool,
    log: SessionLog,
) -> dict[str, Any]:
    src_ckpt = _resolve_report_path(str(cell1_row["report_json"]), cell1_dir).with_name("ckpt.json")
    saved = json.loads(src_ckpt.read_text(encoding="utf-8"))
    for row in saved["results"]:
        row["judge"] = None  # стираем оценки судьи 27b, чтобы gemma4 оценила те же самые ответы заново
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_ckpt = dest_dir / "ckpt.json"
    if fresh or not dest_ckpt.is_file():
        _write_json(dest_ckpt, saved)
    else:
        # При повторном запуске сохраняем уже выставленные gemma4 вердикты, но проверяем конфиг.
        existing = json.loads(dest_ckpt.read_text(encoding="utf-8"))
        if existing.get("items") != saved.get("items") or existing.get("config") != saved.get("config"):
            _write_json(dest_ckpt, saved)

    cfg = Config.from_dict(saved["config"])
    pipeline = RagPipeline(cfg)
    jcfg = replace(cfg.llm, model=gemma_model)
    judge = LLMJudge(OllamaLLM(client, jcfg))

    def before_judge() -> None:
        client.unload(cfg.llm.model)
        if cfg.embeddings.provider == "ollama":
            client.unload(cfg.embeddings.model)

    def progress(done: int, total: int, r: Any) -> None:
        state = f"{r.judge['faithfulness']:.2f}/{r.judge['completeness']:.2f}" if r.judge and r.judge.get("parsed") else "unparsed"
        log.line(f"[gemma-судья {answerer} {done}/{total}] {r.sample_id}: {state}")

    report = evaluate(
        pipeline,
        samples,
        judge=judge,
        judge_progress=progress,
        before_judge=before_judge,
        checkpoint_path=dest_ckpt,
        resume=True,
    )
    report.save_json(dest_dir / "report.json")
    (dest_dir / "report.md").write_text(
        f"# Кросс-семейный судья `{gemma_model}` на ответах `{answerer}` (dev, baseline)\n\n"
        + report.render_markdown(),
        encoding="utf-8",
    )
    unparsed = sum(1 for r in report.results if not (r.judge and r.judge.get("parsed")))
    return {
        "answerer": answerer,
        "judge": gemma_model,
        "summary": report.aggregate(),
        "judge_unparsed": unparsed,
        "report_json": (dest_dir / "report.json").as_posix(),
    }


def _write_selection_md(path: Path, selection: dict[str, Any]) -> None:
    lines = [
        "# Выбор конфигураций на `dev` (зафиксировано ДО замера выбранных конфигураций на `holdout`)",
        "",
        f"- Версия правила: `{selection['rule_version']}`",
        f"- Ожидаемое число вопросов `dev`: {selection['expected_samples']}",
        f"- Эмбеддер по умолчанию (при равенстве приоритетен): `{selection['default_embedding']}`",
        "",
        "## Текст правила",
        "",
        SELECTION_RULE_TEXT,
        "",
        "## Итог выбора",
        "",
    ]
    for answerer, info in selection["answerers"].items():
        w = info["winner"]
        lines += [
            f"### Ответчик `{answerer}`",
            "",
            f"- **Победитель:** эмбеддер `{w['embedding']}`, профиль `{w['prompt_profile']}`, "
            f"верификатор {'включён' if w['verification'] else 'выключен'}.",
            f"- Гейт ловушек смягчался (`gate_relaxed`): **{'да' if info['gate_relaxed'] else 'нет'}** "
            f"(кандидатов всего {info['total_candidates']}, после гейта судьи {info['after_judge_gate']}, "
            f"после гейта ловушек {info['after_trap_gate']}).",
            f"- Обоснование: {info['reason']}",
            "",
            "| Место | Эмбеддер | Профиль | Верификатор | must_include | false_refusal | trap_refusal | compl. судьи (по напис.) | Выбран |",
            "|---:|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in info["ranking"]:
            lines.append(
                f"| {r['rank']} | {r['embedding']} | {r['prompt_profile']} | "
                f"{'да' if r['verification'] else 'нет'} | {_fmt(r['must_include'], 4)} | "
                f"{_fmt(r['false_refusal'], 4)} | {_fmt(r['trap_refusal'], 4)} | "
                f"{_fmt(r['judge_completeness_answered'], 4)} | {'ДА' if r['is_winner'] else ''} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(val: Any, digits: int = 3) -> str:
    return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "—"


def _write_final_outputs(
    root: Path,
    runner: SessionRunner,
    *,
    args: argparse.Namespace,
    selection: dict[str, Any],
    selection_sha: str,
    dev_candidates: list[CandidateScore],
    holdout_selected: list[dict[str, Any]],
    holdout_ref_27_12: dict[str, dict[str, Any]],
    grid_report: dict[str, Any] | None,
    grid_error: str | None,
    gemma_info: dict[str, Any],
) -> None:
    # Проверка неизменности файла выбора после завершения всех прогонов holdout.
    actual_sel_sha = _sha256_file(root / "selection_on_dev.json")
    if actual_sel_sha != selection_sha:
        raise RuntimeError(
            f"Файл selection_on_dev.json изменился после фиксации ({actual_sel_sha} != {selection_sha})!"
        )
    manifest = runner.manifest
    manifest["selection_sha256"] = selection_sha
    manifest["selection_integrity_check"] = "passed (SHA-256 совпадает с записанным до старта holdout)"
    runner.finish("completed")

    def row_to_csv_dict(
        kind: str, split_name: str, embedding: str, profile: str, verification: bool,
        answerer: str, judge: str, summary: dict[str, Any], judge_unparsed: int,
        report_json: str, note: str, comp_answered: float | None = None,
    ) -> dict[str, Any]:
        return {
            "kind": kind,
            "split": split_name,
            "embedding": embedding,
            "prompt_profile": profile,
            "verification": verification,
            "answerer": answerer,
            "judge": judge,
            "samples": int(summary.get("samples", 0)),
            "judge_unparsed": judge_unparsed,
            "answer/must_include": summary.get("answer/must_include"),
            "answer/token_f1": summary.get("answer/token_f1"),
            "hallucination/trap_refusal_rate": summary.get("hallucination/trap_refusal_rate"),
            "hallucination/false_refusal_rate": summary.get("hallucination/false_refusal_rate"),
            "answer/answered_rate": summary.get("answer/answered_rate"),
            "retrieval/chunk_recall@k": summary.get("retrieval/chunk_recall@k"),
            "retrieval/chunk_mrr": summary.get("retrieval/chunk_mrr"),
            "citations/precision": summary.get("citations/precision"),
            "judge/faithfulness": summary.get("judge/faithfulness"),
            "judge/completeness": summary.get("judge/completeness"),
            "judge/completeness_answered_only": comp_answered,
            "verification/rejected_rate": summary.get("verification/rejected_rate"),
            "latency/mean_s": summary.get("latency/mean_s"),
            "is_refusal_version": "v3",
            "report_json": report_json,
            "note": note,
        }

    csv_rows: list[dict[str, Any]] = []
    for c in dev_candidates:
        summary = {
            "samples": c.samples,
            "answer/must_include": c.must_include,
            "answer/token_f1": c.token_f1,
            "hallucination/trap_refusal_rate": c.trap_refusal,
            "hallucination/false_refusal_rate": c.false_refusal,
            "answer/answered_rate": c.answered_rate,
            "judge/faithfulness": c.judge_faithfulness,
            "judge/completeness": c.judge_completeness_all,
            "verification/rejected_rate": c.verification_rejected_rate,
            "latency/mean_s": c.latency_mean_s,
        }
        is_winner = any(
            info["winner"]["answerer"] == c.answerer
            and info["winner"]["embedding"] == c.embedding
            and info["winner"]["prompt_profile"] == c.prompt_profile
            and info["winner"]["verification"] == c.verification
            for info in selection["answerers"].values()
        )
        csv_rows.append(row_to_csv_dict(
            "dev_candidate", "dev", c.embedding, c.prompt_profile, c.verification,
            c.answerer, c.judge, summary, c.judge_unparsed, c.report_json,
            "выбран на dev победителем" if is_winner else "кандидат 2×3 на dev",
            c.judge_completeness_answered,
        ))
    for r in holdout_selected:
        s = r["summary"]
        res = _row_report_results(r, root)
        csv_rows.append(row_to_csv_dict(
            "holdout_selected", "holdout", r["embedding"], r["prompt_profile"], r["verification"],
            r["answerer"], r["judge"], s, r["judge_unparsed"], r["report_json"],
            r.get("source_label", "свежий замер выбранной на dev конфигурации (1.1.7, is_refusal v3)"),
            _judge_completeness_answered(res),
        ))
    for answerer, r in sorted(holdout_ref_27_12.items()):
        s = r["summary"]
        csv_rows.append(row_to_csv_dict(
            "holdout_baseline_27_12", "holdout", DEFAULT_EMBEDDING, "baseline", False,
            answerer, r["judge"], s, r["judge_unparsed"], r["report_json"],
            r.get("source_label", "эталон baseline 27.12.2026 (is_refusal v3)"),
        ))
    for r in gemma_info.get("answerer_rows", []):
        res = _row_report_results(r, root)
        csv_rows.append(row_to_csv_dict(
            "gemma_dev_answerer", "dev", DEFAULT_EMBEDDING, "baseline", False,
            r["answerer"], r["judge"], r["summary"], r["judge_unparsed"], r["report_json"],
            "gemma4 как ответчик (baseline, qwen3-embedding:0.6b); в автовыбор не включён",
            _judge_completeness_answered(res),
        ))
    for r in gemma_info.get("judge_rows", []):
        res = _row_report_results(r, root)
        csv_rows.append(row_to_csv_dict(
            "gemma_dev_judge", "dev", DEFAULT_EMBEDDING, "baseline", False,
            r["answerer"], r["judge"], r["summary"], r["judge_unparsed"], r["report_json"],
            "gemma4 как судья тех же ответов baseline, что оценивал судья 27b; в автовыбор не включён",
            _judge_completeness_answered(res),
        ))

    final_payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "package_version": manifest.get("package_version", __version__),
        "is_refusal_version": "v3",
        "note": "dev и holdout приведены раздельно; общее среднее на 110 вопросов не вычисляется.",
        "selection_on_dev_sha256": selection_sha,
        "selection_on_dev": selection,
        "holdout_selected": holdout_selected,
        "holdout_baseline_27_12_reference": list(holdout_ref_27_12.values()),
        "gemma4": gemma_info,
        "stage3_grid": {
            "report_json": "stage3_grid_dev/chunk_grid.json" if grid_report else None,
            "best": grid_report.get("best") if grid_report else None,
            "selection_criterion": grid_report.get("selection_criterion") if grid_report else None,
            "error": grid_error,
        },
        "timing": {
            "total_duration_s": manifest.get("total_duration_s"),
            "steps": [
                {k: s.get(k) for k in ("name", "status", "exit_code", "duration_s", "started_at")}
                for s in manifest.get("steps", [])
            ],
        },
    }
    _write_json(root / "FINAL_SUMMARY.json", final_payload)

    csv_path = root / "final_summary.csv"
    fieldnames = list(csv_rows[0].keys()) if csv_rows else ["kind"]
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({
                k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()
            })
    tmp_csv.replace(csv_path)

    # Человекочитаемый отчёт SESSION_REPORT.md простым языком.
    lines = [
        "# Итоговый серверный сеанс периода 1: что прогнано и что получилось",
        "",
        f"- Дата и время завершения: {manifest.get('finished_at')}",
        f"- Версия пакета кода: **{manifest.get('package_version', __version__)}** (на сервере — тег `v1.1.7`)",
        "- Детектор отказов: **`is_refusal` v3** (во всех новых прогонах посчитан сразу кодом 1.1.7; "
        "у переиспользованного baseline 27.12 взят проверенный пересчёт `summary_is_refusal_v3.json`).",
        "- Общее среднее по 110 вопросам **не считается**: `dev` (55 вопросов, открытая часть для выбора настроек) "
        "и `holdout` (55 вопросов, закрытая контрольная часть) показаны **раздельно**.",
        "- Судья во всех основных сравнениях один и тот же — независимая модель "
        f"`{args.judge}` (самосуда нет).",
        "",
        "## 1. Зачем нужен отдельный замер на `holdout` и как гарантирована честность",
        "",
        "`dev` — это тренировочный сборник задач с ответами: на нём сравнивались 6 вариантов настроек для каждой "
        "модели и выбирался лучший. Если бы после этого просто взять лучший результат такого сравнения как «итог», "
        "оценка была бы немного завышенной (выбирался максимум из 6 вариантов, а случайные везения тоже влияют). "
        "Поэтому `holdout` — это закрытый билет на экзамене, который не использовался при выборе:",
        "",
        "1. Выбор лучшего из 6 вариантов сделан программой **по заранее записанному правилу** (код в теге `v1.1.7`).",
        "2. Результат выбора записан в файл `selection_on_dev.json` **до старта прогонов `holdout` выбранных конфигураций**.",
        f"3. SHA-256 этого файла: `{selection_sha}` — записан в журнал `session.log` и `session_manifest.json` "
        f"с отметкой времени; после окончания `holdout` программа заново проверила, что файл не менялся "
        f"(`{manifest.get('selection_integrity_check')}`).",
        "4. На `holdout` прогоняется **только выбранный вариант каждого ответчика** (по одному на `4b` и `9b`).",
        "",
        "<details><summary>Текст предобъявленного правила выбора (нажмите, чтобы раскрыть)</summary>",
        "",
        SELECTION_RULE_TEXT,
        "",
        "</details>",
        "",
    ]

    if grid_report:
        lines += [
            "## 2. Шаг 3.4 — перепроверка сетки разбиения `chunk_size` / `top_k` (только `dev`)",
            "",
            "Ошибка двойного разбиения в коде исправлена ещё в 1.1.4; здесь сетка **впервые реально перепрогнана** "
            f"на открытой половине `dev` набора LinuxCNC-RU-110 v2 ({grid_report.get('answerable_samples')} отвечаемых "
            f"вопросов, корпус — один документ `{DEFAULT_DOCUMENT}`, эмбеддер `{DEFAULT_EMBEDDING}`, без LLM).",
            "",
            f"Критерий выбора в сетке: {grid_report.get('selection_criterion')}.",
            "",
            "| chunk_size | top_k | Чанков в индексе (факт) | chunk_recall | chunk_mrr | recall док. | MRR док. |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in grid_report["results"]:
            lines.append(
                f"| {r['chunk_size']} | {r['top_k']} | {r['chunks']} | "
                f"{_fmt(r.get('chunk_recall'))} | {_fmt(r.get('chunk_mrr'))} | "
                f"{_fmt(r.get('recall'))} | {_fmt(r.get('mrr'))} |"
            )
        best = grid_report["best"]
        lines += [
            "",
            f"Лучшая строка по этому критерию: `chunk_size={best['chunk_size']}`, `top_k={best['top_k']}` "
            f"(chunk_mrr = {_fmt(best.get('chunk_mrr'))}). **Важно:** в факторном плане ниже все конфигурации "
            "прогонялись с зафиксированными `chunk_size=900`, `chunk_overlap=150`, `top_k=5`, чтобы сравнивать "
            "ровно факторы (эмбеддер, профиль, верификатор). Автоматической замены дефолтов `Config` сетка не делает.",
            "",
        ]
    elif not args.skip_stage3_grid:
        lines += [
            "## 2. Шаг 3.4 — сетка разбиения",
            "",
            f"Сетка не дала итогового файла (причина/ошибка: `{grid_error or 'см. session.log'}`). Основной план этапа 4 это не блокировало.",
            "",
        ]

    lines += [
        "## 3. Сравнение режимов и эмбеддингов на `dev` (55 вопросов: 47 обычных + 8 ловушек)",
        "",
        "Каждая ячейка — отдельная папка с собственным изолированным индексом и `summary.json`. "
        "`must_include` — доля обязательных русских фактов (по всем 47 отвечаемым, отказ = 0). "
        "`false_refusal` — доля ложных отказов на обычных вопросах (ниже лучше). `trap_refusal` — доля "
        "отражённых ловушек (выше лучше, шаг одной ловушки = 0,125). Колонка «Судья JSON» — сколько вердиктов "
        "судьи удалось разобрать (норма — `55/55`). Время ответа — только проход генерации (+ верификатор), без судьи.",
        "",
    ]
    for answerer in dict.fromkeys(c.answerer for c in dev_candidates):
        sub = [c for c in dev_candidates if c.answerer == answerer]
        lines += [
            f"### Ответчик `{answerer}` (судья `{sub[0].judge if sub else args.judge}`)",
            "",
            "| Эмбеддер | Режим | must_include | false_refusal | trap_refusal | answered | token_f1 | судья faith | судья compl. (напис.) | Судья JSON | отклон. вериф. | время, с | Победитель |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        win = selection["answerers"][answerer]["winner"]
        for c in sub:
            mode = c.prompt_profile + (" + вериф." if c.verification else "")
            chosen = (
                c.embedding == win["embedding"]
                and c.prompt_profile == win["prompt_profile"]
                and c.verification == win["verification"]
            )
            lines.append(
                f"| {c.embedding} | {mode} | {_fmt(c.must_include)} | {_fmt(c.false_refusal)} | "
                f"{_fmt(c.trap_refusal)} | {_fmt(c.answered_rate)} | {_fmt(c.token_f1)} | "
                f"{_fmt(c.judge_faithfulness)} | {_fmt(c.judge_completeness_answered)} | "
                f"{c.samples - c.judge_unparsed}/{c.samples} | {_fmt(c.verification_rejected_rate)} | "
                f"{_fmt(c.latency_mean_s, 2)} | {'**ДА**' if chosen else ''} |"
            )
        info = selection["answerers"][answerer]
        lines += [
            "",
            f"**Выбрано для `{answerer}`:** эмбеддер `{win['embedding']}`, профиль `{win['prompt_profile']}`, "
            f"верификатор {'включён' if win['verification'] else 'выключен'}. {info['reason']}"
            + (" **Внимание:** `gate_relaxed=True` — ни один кандидат не набрал 8/8 ловушек, выбирали среди наименее провальных по ловушкам." if info["gate_relaxed"] else ""),
            "",
        ]

    lines += [
        "## 4. Однократный контрольный замер на `holdout` (55 вопросов: 47 обычных + 8 ловушек)",
        "",
        "В таблице рядом показаны: (а) эталонный базовый прогон `baseline` от 27.12.2026 (приведён к `is_refusal` v3, "
        "чтобы сравнение отказов было один в один) и (б) выбранный на `dev` вариант для каждого ответчика. "
        "Эти два столбца сравнения отвечают на вопрос: **«дал ли подбор настроек на `dev` реальный выигрыш на "
        "закрытом экзамене `holdout`, которого подбор не видел?»**",
        "",
        "| Источник строки | Ответчик | Эмбеддер | Режим | must_include | false_refusal | trap_refusal | answered | судья faith | судья compl. (напис.) | Судья JSON | время, с |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for answerer in args.answerers:
        ref = holdout_ref_27_12.get(answerer)
        if ref:
            s = ref["summary"]
            lines.append(
                f"| baseline 27.12 (v3, эталон) | {answerer} | `{DEFAULT_EMBEDDING}` | baseline | "
                f"{_fmt(s.get('answer/must_include'))} | {_fmt(s.get('hallucination/false_refusal_rate'))} | "
                f"{_fmt(s.get('hallucination/trap_refusal_rate'))} | {_fmt(s.get('answer/answered_rate'))} | "
                f"{_fmt(s.get('judge/faithfulness'))} | — | {int(s.get('samples', 55)) - ref['judge_unparsed']}/{int(s.get('samples', 55))} | {_fmt(s.get('latency/mean_s'), 2)} |"
            )
        for r in holdout_selected:
            if r["answerer"] != answerer:
                continue
            s = r["summary"]
            results = _row_report_results(r, root)
            src_label = "переиспользован baseline 27.12 (тот же вариант победил)" if r.get("reused_from") else "**выбранный на dev (свежий замер 1.1.7)**"
            lines.append(
                f"| {src_label} | {answerer} | `{r['embedding']}` | {r['prompt_profile']}"
                f"{'+вериф.' if r['verification'] else ''} | {_fmt(s.get('answer/must_include'))} | "
                f"{_fmt(s.get('hallucination/false_refusal_rate'))} | {_fmt(s.get('hallucination/trap_refusal_rate'))} | "
                f"{_fmt(s.get('answer/answered_rate'))} | {_fmt(s.get('judge/faithfulness'))} | "
                f"{_fmt(_judge_completeness_answered(results))} | {int(s.get('samples', 55)) - r['judge_unparsed']}/{int(s.get('samples', 55))} | {_fmt(s.get('latency/mean_s'), 2)} |"
            )

    lines += ["", "## 5. Дополнительная проверка `gemma4:12b` (вне основного автовыбора)", ""]
    if args.skip_gemma4:
        lines.append("Пропущено по флагу `--skip-gemma4`.")
    else:
        lines.append(f"Статус: **{gemma_info.get('status', 'неизвестен')}**.")
        if gemma_info.get("probe_error"):
            lines.append(f"Причина пропуска: {gemma_info['probe_error']}")
        for r in gemma_info.get("answerer_rows", []):
            s = r["summary"]
            lines.append(
                f"- **Как ответчик** (`baseline`, эмбеддер `{DEFAULT_EMBEDDING}`, судья `{r['judge']}`, `dev`): "
                f"`must_include` = {_fmt(s.get('answer/must_include'))}, `false_refusal` = "
                f"{_fmt(s.get('hallucination/false_refusal_rate'))}, `trap_refusal` = "
                f"{_fmt(s.get('hallucination/trap_refusal_rate'))}, `judge/faithfulness` = {_fmt(s.get('judge/faithfulness'))}, "
                f"JSON судьи ок: {int(s.get('samples', 55)) - r['judge_unparsed']}/{int(s.get('samples', 55))}."
            )
        for r in gemma_info.get("judge_rows", []):
            s = r["summary"]
            lines.append(
                f"- **Как судья** ответов `{r['answerer']}` (`baseline` на `dev`): `judge/faithfulness` = "
                f"{_fmt(s.get('judge/faithfulness'))}, `judge/completeness` = {_fmt(s.get('judge/completeness'))}, "
                f"разобрано вердиктов: {int(s.get('samples', 55)) - r['judge_unparsed']}/{int(s.get('samples', 55))} "
                f"(сравнить с оценками судьи `{args.judge}` тех же ответов — в таблице `dev` выше, строка `baseline`)."
            )

    lines += [
        "",
        "## 6. Сколько шло время и какие ограничения остаются",
        "",
        f"Общее время работы скрипта сеанса: **{(manifest.get('total_duration_s') or 0) / 60:.1f} мин** "
        f"(установка окружения, скачивание моделей и первичная настройка выполнялись до старта скрипта).",
        "",
        "| Шаг | Статус | Длительность, мин |",
        "|---|---|---:|",
    ]
    for s in manifest.get("steps", []):
        lines.append(f"| {s['name']} | {s['status']} | {(s.get('duration_s') or 0) / 60:.2f} |")

    lines += [
        "",
        "**Честные ограничения (для комиссии и пользователей):**",
        "- Корпус — один 10-страничный фрагмент англоязычного руководства LinuxCNC 2.9 (разделы 1.3–1.4), вопросы и русские эталоны составлены вручную, **без внешнего ревью инженерами по ЧПУ** (осознанное ограничение разметки, зафиксированное решением от 27.12.2026).",
        "- Основные ответчики (`4b`, `9b`) и основной судья (`27b`) — одного семейства Qwen3.5 (разные веса, самосуда нет, но слепые зоны семейства возможны). Дополнительный судья `gemma4:12b` из другого семейства приведён отдельно выше.",
        "- Оценки `judge/*` идут вместе с `must_include` и отказами: `judge/*` усредняются только по разобранным вердиктам (поэтому выбор гейтится на `judge_unparsed == 0`), а `judge/hallucination_rate = 1 − faith` не равен «проценту выдуманных предложений».",
        "- Проверка дала точность на **одном** наборе вопросов; разброс между повторами при `temperature=0.1` может давать разницу порядка 1 вопроса (в `holdout` 1 ловушка = 12,5 п.п. `trap_refusal`).",
        "",
        "Все машинные данные — в `FINAL_SUMMARY.json` и `final_summary.csv`; полные тексты ответов и вердикты каждой связки — в `dev/.../pairs/*/report.json` и `holdout_final/.../report.json`.",
        "",
    ]
    (root / "SESSION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Манифест контрольных сумм для всех файлов отчёта, которые пойдут в Git (без ckpt и индексов).
    sums: list[str] = []
    for file in sorted(root.rglob("*")):
        if not file.is_file():
            continue
        rel = file.relative_to(root)
        if file.name in ("ckpt.json", "SHA256SUMS.txt", "session.log") or "indexes" in rel.parts or file.name.endswith(".tmp"):
            continue
        sums.append(f"{_sha256_file(file)}  {rel.as_posix()}")
    (root / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


def run_session(args: argparse.Namespace) -> int:
    root = Path(args.output_dir).resolve()
    runner = SessionRunner(root, fresh=args.fresh)
    log = runner.log
    manifest = runner.manifest
    manifest["config_file"] = str(Path(args.config).resolve())
    manifest["judge_model"] = args.judge
    manifest["answerers"] = list(args.answerers)
    manifest["embeddings"] = list(args.embeddings)
    runner._save_manifest()

    try:
        cfg_base = Config.load(args.config)
        client = OllamaClient(cfg_base.ollama)
        log.line("Проверка Ollama и наличия обязательных моделей...")
        ensure_models(client, [*args.answerers, args.judge, *args.embeddings])
        log.line("Все обязательные модели на месте.")

        samples_dev = select_eval_samples(DEV_DATASET, "dev", args.limit)
        expected_samples = len(samples_dev)

        # Шаг A: сетка 3.4 на dev (без LLM, только поиск).
        grid_report: dict[str, Any] | None = None
        grid_error: str | None = None
        if not args.skip_stage3_grid:
            grid_dir = (root / "stage3_grid_dev").resolve()
            code = runner.run_step(
                "Шаг 3.4: сетка chunk_size/top_k на dev (без LLM)",
                [
                    sys.executable, "scripts/run_stage3_experiments.py", "grid",
                    DEFAULT_DOCUMENT, DEV_DATASET,
                    "--split", "dev", "--embedding-model", args.embeddings[0],
                    "--output-dir", str(grid_dir),
                ],
                fatal=False,
            )
            grid_json = grid_dir / "chunk_grid.json"
            if code == 0 and grid_json.is_file():
                grid_report = json.loads(grid_json.read_text(encoding="utf-8"))
            else:
                grid_error = f"run_stage3_experiments.py вернул код {code} (см. session.log)"
                log.line("ВНИМАНИЕ: " + grid_error + " — продолжаю основной план этапа 4.")

        # Шаг B+C: полное пересечение 2 эмбеддера × 3 профиля на dev.
        dev_candidates: list[CandidateScore] = []
        first_cell_rows: dict[str, tuple[dict[str, Any], Path]] = {}
        for emb in args.embeddings:
            for pslug, profile, verif in PROFILES:
                cell_dir = (root / "dev" / _slug(emb) / pslug).resolve()
                mode_name = f"{profile}{' + verification' if verif else ''}"
                code = runner.run_step(
                    f"dev 2×3: эмбеддер {emb}, режим {mode_name} (ответчики {', '.join(args.answerers)}, судья {args.judge})",
                    _matrix_cmd(
                        pairs=[f"{a}={args.judge}" for a in args.answerers],
                        dataset=DEV_DATASET,
                        split="dev",
                        config=args.config,
                        embedding=emb,
                        prompt_profile=profile,
                        verification=verif,
                        output_dir=cell_dir,
                        limit=args.limit,
                        fresh=args.fresh,
                    ),
                    fatal=True,
                )
                assert code == 0
                for answerer in args.answerers:
                    c = load_candidate_from_cell(
                        cell_dir,
                        session_root=root,
                        answerer=answerer,
                        judge_model=args.judge,
                        embedding=emb,
                        prompt_profile=profile,
                        verification=verif,
                    )
                    dev_candidates.append(c)
                    if emb == DEFAULT_EMBEDDING and pslug == "baseline":
                        first_cell_rows[answerer] = (
                            _find_pair_row(cell_dir, answerer, args.judge), cell_dir
                        )
        _write_json(
            root / "dev_candidates.json",
            [asdict(c) for c in dev_candidates],
        )

        # Шаг D: фиксация выбора на dev ДО holdout.
        log.line("Фиксирую выбор победителей на dev до любых новых запусков на holdout...")
        sel_path = root / "selection_on_dev.json"
        selection = select_winners(
            dev_candidates, default_embedding=DEFAULT_EMBEDDING, expected_samples=expected_samples
        )
        if sel_path.is_file() and not args.fresh:
            previous = json.loads(sel_path.read_text(encoding="utf-8"))
            if previous != selection:
                raise RuntimeError(
                    "Существующий selection_on_dev.json отличается от заново вычисленного по dev — "
                    "отказ продолжать, чтобы не было подмены выбора после holdout."
                )
            log.line("Существующий selection_on_dev.json совпал с пересчитанным — продолжаю по нему.")
        else:
            _write_json(sel_path, selection)
        selection_sha = _sha256_file(sel_path)
        (root / "selection_on_dev.sha256").write_text(
            f"{selection_sha}  selection_on_dev.json\n", encoding="utf-8"
        )
        _write_selection_md(root / "selection_on_dev.md", selection)
        manifest["selection_sha256"] = selection_sha
        manifest["selection_locked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        runner._save_manifest()
        log.line(f"SELECTION_ON_DEV_SHA256={selection_sha} — зафиксировано ДО старта holdout.")

        # Шаг E: однократный контрольный замер выбранных конфигураций на holdout.
        holdout_ref_27_12 = load_repo_baseline_holdout(args.judge)
        holdout_selected: list[dict[str, Any]] = []
        for answerer in args.answerers:
            win = selection["answerers"][answerer]["winner"]
            ref = holdout_ref_27_12.get(answerer)
            if not args.force_holdout_rerun and is_default_baseline(win, DEFAULT_EMBEDDING) and ref:
                log.line(
                    f"На holdout для {answerer} выбран исходный baseline — переиспользуем точно "
                    "измеренный результат 27.12.2026 (is_refusal v3, SHA-256 отчёта проверен), "
                    "повторная генерация не нужна."
                )
                s = ref["summary"]
                holdout_selected.append({
                    "answerer": answerer,
                    "judge": args.judge,
                    "summary": s,
                    "judge_unparsed": ref["judge_unparsed"],
                    "report_json": ref["report_json"],
                    "embedding": win["embedding"],
                    "prompt_profile": win["prompt_profile"],
                    "verification": win["verification"],
                    "reused_from": "reports/server_matrix_2026_12_27/holdout (27.12.2026, is_refusal v3)",
                    "source_label": ref["source_label"],
                    "selection_sha256": selection_sha,
                })
            else:
                hdir = (root / "holdout_final" / _slug(answerer)).resolve()
                runner.run_step(
                    f"holdout контрольный замер выбранной конфигурации {answerer} "
                    f"(эмбеддер {win['embedding']}, {win['prompt_profile']}, верификатор={win['verification']})",
                    _matrix_cmd(
                        pairs=[f"{answerer}={args.judge}"],
                        dataset=HOLDOUT_DATASET,
                        split=None,  # holdout.jsonl — это ровно строки split=holdout в исходном порядке
                        config=args.config,
                        embedding=win["embedding"],
                        prompt_profile=win["prompt_profile"],
                        verification=win["verification"],
                        output_dir=hdir,
                        limit=args.limit,
                        fresh=args.fresh,
                    ),
                    fatal=True,
                )
                row = _find_pair_row(hdir, answerer, args.judge)
                results = _row_report_results(row, hdir)
                holdout_selected.append({
                    "answerer": answerer,
                    "judge": args.judge,
                    "summary": row["summary"],
                    "judge_unparsed": _judge_unparsed_from_results(results),
                    "report_json": row["report_json"],
                    "embedding": win["embedding"],
                    "prompt_profile": win["prompt_profile"],
                    "verification": win["verification"],
                    "reused_from": None,
                    "source_label": f"свежий замер выбранной на dev конфигурации (код {__version__}, is_refusal v3)",
                    "selection_sha256": selection_sha,
                })
        _write_json(
            root / "holdout_final" / "selected_holdout_summary.json",
            {"selection_on_dev_sha256": selection_sha, "pairs": holdout_selected},
        )
        log.line("Основные контрольные замеры на holdout завершены и сохранены.")

        # Шаг F: gemma4:12b — необязательный блок после сохранения основных итогов.
        gemma_info: dict[str, Any] = {
            "enabled": not args.skip_gemma4,
            "model": args.gemma_model,
            "status": "pending",
            "answerer_rows": [],
            "judge_rows": [],
            "probe_error": None,
        }
        if args.skip_gemma4:
            gemma_info["status"] = "skipped_by_flag"
        else:
            probe_reason = ""
            try:
                ensure_models(client, [args.gemma_model])
            except RuntimeError as exc:
                probe_reason = f"модель не установлена в Ollama ({exc})"
            if not probe_reason and "qwen3.5:4b" in first_cell_rows:
                cell1_row, cell1_dir = first_cell_rows["qwen3.5:4b"]
                probe_reason = _probe_gemma(client, cfg_base, args.gemma_model, cell1_row, cell1_dir)

            if probe_reason:
                gemma_info["status"] = "skipped_probe_failed"
                gemma_info["probe_error"] = probe_reason
                log.line(f"ВНИМАНИЕ: блок gemma4 пропущен: {probe_reason}. Основные итоги уже сохранены.")
            else:
                log.line(f"Проба {args.gemma_model} прошла (генерация + JSON судьи). Запускаю блок gemma4 на dev.")
                gemma_root = (root / "gemma4").resolve()
                ans_code = runner.run_step(
                    f"gemma4 как ответчик на dev ({args.gemma_model} → {args.judge}, baseline)",
                    _matrix_cmd(
                        pairs=[f"{args.gemma_model}={args.judge}"],
                        dataset=DEV_DATASET,
                        split="dev",
                        config=args.config,
                        embedding=DEFAULT_EMBEDDING,
                        prompt_profile="baseline",
                        verification=False,
                        output_dir=gemma_root / "answerer_dev",
                        limit=args.limit,
                        fresh=args.fresh,
                    ),
                    fatal=False,
                )
                if ans_code == 0 and (gemma_root / "answerer_dev" / "summary.json").is_file():
                    try:
                        gemma_info["answerer_rows"].append(
                            _find_pair_row(gemma_root / "answerer_dev", args.gemma_model, args.judge)
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.line(f"ВНИМАНИЕ: не удалось прочитать сводку ответчика gemma4: {exc}")
                else:
                    log.line("ВНИМАНИЕ: прогон gemma4-ответчика завершился ошибкой — переходим к gemma4-судье.")

                cross_ok = True
                for answerer in args.answerers:
                    if answerer not in first_cell_rows:
                        continue
                    cell1_row, cell1_dir = first_cell_rows[answerer]
                    gdir = (gemma_root / "judge_dev" / _slug(answerer)).resolve()
                    try:
                        runner.log.line(f"=== gemma4 как судья ответов {answerer} (baseline, dev) ===")
                        row = _run_gemma_cross_judge(
                            client=client,
                            cell1_row=cell1_row,
                            cell1_dir=cell1_dir,
                            answerer=answerer,
                            gemma_model=args.gemma_model,
                            dest_dir=gdir,
                            samples=samples_dev,
                            fresh=args.fresh,
                            log=log,
                        )
                        gemma_info["judge_rows"].append(row)
                        _write_json(gdir / "pair_summary.json", row)
                    except Exception as exc:  # noqa: BLE001
                        cross_ok = False
                        gemma_info.setdefault("errors", []).append(f"gemma-судья для {answerer}: {exc}")
                        log.line(f"ВНИМАНИЕ: gemma4-судья для {answerer} завершился ошибкой: {exc}")

                gemma_info["status"] = (
                    "ok" if (gemma_info["answerer_rows"] and gemma_info["judge_rows"]) else "partial"
                )
                if not cross_ok:
                    gemma_info["status"] = "partial"
                _write_json(gemma_root / "gemma4_summary.json", gemma_info)
                runner._save_manifest()

        _write_final_outputs(
            root,
            runner,
            args=args,
            selection=selection,
            selection_sha=selection_sha,
            dev_candidates=dev_candidates,
            holdout_selected=holdout_selected,
            holdout_ref_27_12=holdout_ref_27_12,
            grid_report=grid_report,
            grid_error=grid_error,
            gemma_info=gemma_info,
        )
        log.line("=" * 70)
        log.line(f"СЕАНС ПОЛНОСТЬЮ ЗАВЕРШЁН. Итоговый отчёт: {root / 'SESSION_REPORT.md'}")
        log.line(f"Общая длительность скрипта: {(runner.manifest['total_duration_s']) / 60:.2f} мин.")
        log.line("=" * 70)
        return 0
    except KeyboardInterrupt:
        runner.finish("interrupted")
        log.line("Прервано пользователем (Ctrl+C). Повторите ту же команду без --fresh для продолжения с чекпоинтов.")
        return 130
    except Exception as exc:
        runner.finish("failed")
        log.line(f"ОШИБКА СЕАНСА: {exc}")
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", default="config.example.yaml", help="базовый YAML-конфиг (по умолчанию config.example.yaml)")
    parser.add_argument("--output-dir", default="reports/period1_final_2026_12_27", help="корневая папка результатов сеанса")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help=f"основной независимый судья (по умолчанию {DEFAULT_JUDGE})")
    parser.add_argument("--answerers", nargs="+", default=list(DEFAULT_ANSWERERS), help="рабочие модели для факторного плана (по умолчанию qwen3.5:4b qwen3.5:9b)")
    parser.add_argument("--embeddings", nargs="+", default=list(DEFAULT_EMBEDDINGS), help="эмбеддеры Ollama для факторного плана (по умолчанию qwen3-embedding:0.6b bge-m3)")
    parser.add_argument("--gemma-model", default=DEFAULT_GEMMA, help=f"дополнительная модель из другого семейства (по умолчанию {DEFAULT_GEMMA})")
    parser.add_argument("--skip-gemma4", action="store_true", help="не запускать необязательный блок gemma4")
    parser.add_argument("--skip-stage3-grid", action="store_true", help="не запускать сетку разбиения шага 3.4")
    parser.add_argument("--force-holdout-rerun", action="store_true", help="даже победивший baseline на holdout прогонять заново (по умолчанию берётся уже измеренный 27.12.2026)")
    parser.add_argument("--limit", type=int, default=None, help="ограничить число вопросов в каждой половине (ТОЛЬКО для короткой дымовой проверки; не для итоговых отчётов)")
    parser.add_argument("--fresh", action="store_true", help="пересчитать все ответы/вердикты заново и перезаписать выбор на dev (без флага — продолжение с чекпоинтов)")
    parser.add_argument("--dry-run", action="store_true", help="только напечатать порядок команд и правило выбора; Ollama не вызывается, файлы не создаются")
    return parser


def print_dry_run(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).resolve()
    print("DRY-RUN: ничего не запускается, Ollama не вызывается, файлы на диске не создаются.\n")
    print(f"Корень результатов: {root}")
    print(f"Базовый конфиг: {args.config}, основной судья: {args.judge}, ответчики: {args.answerers}, эмбеддеры: {args.embeddings}\n")
    n = 1
    if not args.skip_stage3_grid:
        print(f"{n}. Шаг 3.4 (сетка на dev):")
        print("   " + subprocess.list2cmdline([
            sys.executable, "scripts/run_stage3_experiments.py", "grid",
            DEFAULT_DOCUMENT, DEV_DATASET, "--split", "dev",
            "--embedding-model", args.embeddings[0],
            "--output-dir", str((root / "stage3_grid_dev").resolve()),
        ]))
        n += 1
    print(f"{n}. Факторный план 2×3 на dev (каждый вариант — в свою папку):")
    for emb in args.embeddings:
        for pslug, profile, verif in PROFILES:
            cmd = _matrix_cmd(
                pairs=[f"{a}={args.judge}" for a in args.answerers],
                dataset=DEV_DATASET, split="dev", config=args.config,
                embedding=emb, prompt_profile=profile, verification=verif,
                output_dir=(root / "dev" / _slug(emb) / pslug).resolve(),
                limit=args.limit, fresh=args.fresh,
            )
            print("   " + subprocess.list2cmdline(cmd))
    print(f"{n + 1}. Фиксация selection_on_dev.json + SHA-256 ДО старта holdout (правило ниже).")
    print(f"{n + 2}. Контрольный замер на holdout (только по 1 выбранной конфигурации на каждый ответчик;")
    print("   победивший baseline qwen3-embedding:0.6b без верификатора берётся из reports/server_matrix_2026_12_27/holdout):")
    for answerer in args.answerers:
        # В dry-run иллюстрируем шаблон команды для случая не-baseline победителя.
        cmd = _matrix_cmd(
            pairs=[f"{answerer}={args.judge}"],
            dataset=HOLDOUT_DATASET, split=None, config=args.config,
            embedding="<победитель_dev>", prompt_profile="<профиль_dev>", verification=False,
            output_dir=(root / "holdout_final" / _slug(answerer)).resolve(),
            fresh=args.fresh,
        )
        print("   " + subprocess.list2cmdline(cmd))
    print(f"{n + 3}. Необязательный блок gemma4 ({'ПРОПУЩЕН флагом' if args.skip_gemma4 else f'{args.gemma_model}: проба генерации и JSON судьи, затем ответчик на dev и судья готовых ответов 4b/9b'}):")
    if not args.skip_gemma4:
        print("   " + subprocess.list2cmdline(_matrix_cmd(
            pairs=[f"{args.gemma_model}={args.judge}"],
            dataset=DEV_DATASET, split="dev", config=args.config,
            embedding=DEFAULT_EMBEDDING, prompt_profile="baseline", verification=False,
            output_dir=(root / "gemma4" / "answerer_dev").resolve(),
            limit=args.limit, fresh=args.fresh,
        )))
    print(f"{n + 4}. Финал: FINAL_SUMMARY.json, final_summary.csv, SESSION_REPORT.md, SHA256SUMS.txt (без среднего на 110).")
    print("\n" + SELECTION_RULE_TEXT)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print_dry_run(args)
        return 0
    try:
        return run_session(args)
    except (ValueError, RuntimeError, OllamaError, FileNotFoundError) as exc:
        print(f"Ошибка сеанса: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
