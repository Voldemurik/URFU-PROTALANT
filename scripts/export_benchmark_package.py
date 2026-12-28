#!/usr/bin/env python3
"""Собрать офлайн публикационный пакет LinuxCNC-RU-110 v2 (Hugging Face Datasets / Zenodo).

Скрипт НЕ требует GPU, Ollama или интернета и ничего не загружает во внешние сервисы:
он только проверяет разметку, копирует файлы в выходную папку (`dist/linuxcnc-ru-110-v2`),
создаёт карточку `README.md` с лицензиями и реальными базовыми метриками 27.12.2026,
считает `SHA256SUMS.txt` и упаковывает всё в ZIP-архив рядом с папкой.

Фактическая публикация на huggingface.co / zenodo.org выполняется вручную с учётной записи
на соответствующей площадке (см. docs/evaluation.md и data/eval/README.md).

Использование:
    python scripts/export_benchmark_package.py
    python scripts/export_benchmark_package.py --out-dir dist/linuxcnc-ru-110-v2 --no-zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from techdoc_assistant import __version__
from techdoc_assistant.evaluation.dataset import EvalSample, load_dataset
from techdoc_assistant.evaluation.validate import validate

DEFAULT_DATASET = Path("data/eval/linuxcnc_ru_110.jsonl")
DEFAULT_HOLDOUT_DATASET = Path("data/eval/holdout.jsonl")
DEFAULT_DOCS_ROOT = Path("data/test_docs")
DEFAULT_DOCUMENT = Path("data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md")
DEFAULT_REPORT_DIR = Path("reports/server_matrix_2026_12_27")
DEFAULT_FINAL_SESSION_DIR = Path("reports/period1_final_2026_12_27")
DEFAULT_OUT_DIR = Path("dist/linuxcnc-ru-110-v2")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_lf_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.replace(b"\r\n", b"\n"))


def _write_lf_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")


def _load_v3_rows(split_dir: Path) -> list[dict[str, Any]]:
    v3 = split_dir / "summary_is_refusal_v3.json"
    if not v3.is_file():
        raise FileNotFoundError(
            f"Нет файла пересчёта {v3}. Базовые метрики в карточке берутся строго из "
            "проверенного summary_is_refusal_v3.json (is_refusal v3)."
        )
    data = json.loads(v3.read_text(encoding="utf-8"))
    rows = list(data.get("pairs", []))
    if not rows:
        raise ValueError(f"В {v3} пустой список pairs")
    for row in rows:
        if int(row.get("judge_unparsed", 0)) != 0:
            raise ValueError(f"В {v3} есть строка с judge_unparsed != 0: {row['answerer']}")
    return rows


def _fmt(value: Any) -> str:
    return f"{float(value):.3f}" if isinstance(value, (int, float)) else "—"


def _metrics_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Ответчик | Судья | Вопросов | must_include | token_f1 | trap_refusal | false_refusal | answered | судья faith. | судья compl. | Судья JSON ок |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        s = row["summary"]
        n = int(s.get("samples", 0))
        lines.append(
            f"| `{row['answerer']}` | `{row['judge']}` | {n} | "
            f"{_fmt(s.get('answer/must_include'))} | {_fmt(s.get('answer/token_f1'))} | "
            f"{_fmt(s.get('hallucination/trap_refusal_rate'))} | "
            f"{_fmt(s.get('hallucination/false_refusal_rate'))} | "
            f"{_fmt(s.get('answer/answered_rate'))} | "
            f"{_fmt(s.get('judge/faithfulness'))} | {_fmt(s.get('judge/completeness'))} | "
            f"{n - int(row['judge_unparsed'])}/{n} |"
        )
    return "\n".join(lines)


def _session_row_line(label: str, row: dict[str, Any], *, is_reference: bool = False) -> str:
    s = row["summary"]
    n = int(s.get("samples", 0))
    unparsed = int(row.get("judge_unparsed", 0))
    if is_reference:
        # Эталон 27.12 — всегда baseline на qwen3-embedding:0.6b без верификатора;
        # в записи эталона FINAL_SUMMARY.json эти поля не дублируются.
        mode = str(row.get("prompt_profile") or "baseline")
        emb = str(row.get("embedding") or "qwen3-embedding:0.6b")
        src = "эталон 27.12 (пересчёт is_refusal v3)"
    else:
        mode = str(row.get("prompt_profile") or "—")
        if row.get("verification"):
            mode += " + вериф."
        emb = str(row.get("embedding") or "—")
        src = "переиспользован замер 27.12" if row.get("reused_from") else "свежий замер сеанса"
    return (
        f"| {label} | `{row.get('answerer', '—')}` | `{emb}` | {mode} | {src} | {n} | "
        f"{_fmt(s.get('answer/must_include'))} | {_fmt(s.get('answer/token_f1'))} | "
        f"{_fmt(s.get('hallucination/trap_refusal_rate'))} | "
        f"{_fmt(s.get('hallucination/false_refusal_rate'))} | "
        f"{_fmt(s.get('judge/faithfulness'))} | {_fmt(s.get('judge/completeness'))} | "
        f"{n - unparsed}/{n} |"
    )


def build_final_session_section(
    summary: dict[str, Any],
    *,
    session_manifest: dict[str, Any] | None = None,
    grid_report: dict[str, Any] | None = None,
) -> str:
    """Построить раздел карточки строго по реальному FINAL_SUMMARY.json итогового сеанса."""
    created = str(summary.get("created_at") or "").split(" ")[0] or "дата в FINAL_SUMMARY.json"
    version = summary.get("package_version", "—")
    sel = summary.get("selection_on_dev") or {}
    lines = [
        f"## 7. Итоговый замер выбранных конфигураций периода 1 ({created}, пакет кода {version} для замеров, время UTC на сервере)",
        "",
        "Это результаты итогового серверного сеанса `run_period1_final_session.py`",
        "(полный разбор, все 6 кандидатов на ответчика и ограничения — в репозитории",
        "`reports/period1_final_2026_12_27/SESSION_REPORT.md` и `docs/evaluation.md`).",
        f"«Пакет кода {version} для замеров» — это версия кода (Git-тег `v{version}`), которым на сервере",
        "выполнялись сами замеры; пересборка пакета датасета новее версией только добавляет готовые",
        "таблицы в эту карточку и не пересчитывает метрики.",
        "",
        "Во всех таблицах ниже числа даны через точку. Колонки `судья faith.` и `судья compl.` — это",
        "средние баллы LLM-судьи по всем 55 строкам с разобранным вердиктом (включая ловушки и отказы,",
        "которые судья оценивает не всегда последовательно), поэтому главными критериями выбора служат",
        "детерминированные `must_include`, `trap_refusal` и `false_refusal` (`is_refusal` v3).",
        "",
        "Как гарантировалась честность проверки:",
        "1. На открытой половине `dev` (55 вопросов) сравнивались 6 вариантов на ответчика:",
        "   2 эмбеддера (`qwen3-embedding:0.6b`, `bge-m3`) × 3 режима (`baseline`, `strict`,",
        "   `strict + verification`) при едином судье `qwen3.5:27b`.",
        "2. Победитель для каждого ответчика выбирался заранее записанным в коде правилом,",
        "   затем `selection_on_dev.json` сохранялся с контрольной суммой SHA-256 **до**",
        "   старта проверки выбранных вариантов на `holdout`.",
        f"   - SHA-256 `selection_on_dev.json`: `{summary.get('selection_on_dev_sha256', '—')}`",
    ]
    if session_manifest:
        integ = session_manifest.get("selection_integrity_check")
        if integ:
            lines.append(f"   - Проверка неизменности файла после `holdout`: **{integ}**.")
        locked_at = session_manifest.get("selection_locked_at")
        if locked_at:
            lines.append(f"   - Время фиксации выбора (до `holdout`, UTC на сервере): `{locked_at}`.")
    lines.append(f"   - Версия правила выбора: `{sel.get('rule_version', '—')}`.")
    lines += [
        "3. На `holdout` запускался **только** выбранный вариант каждого ответчика (по одному",
        "   разу). Если победил исходный `baseline` на `qwen3-embedding:0.6b` без верификатора,",
        "   переиспользовался уже измеренный 27.12.2026 результат с пересчётом отказов `is_refusal` v3.",
        "4. Метрики `dev` и `holdout` ниже приведены **раздельно** — среднее на 110 не считается.",
        "",
        "### Победители на `dev` (по предобъявленному правилу)",
        "",
        "| Ответчик | Победивший эмбеддер | Режим | Верификатор | Гейт ловушек | Обоснование |",
        "|---|---|---|---|---|---|",
    ]
    for answerer, info in (sel.get("answerers") or {}).items():
        w = info.get("winner", {})
        mode = w.get("prompt_profile", "—")
        reason = str(info.get("reason", "")).replace("|", "/").replace("\n", " ")
        gate_note = "смягчён (100% нет ни у одного)" if info.get("gate_relaxed") else "trap_refusal = 1.0"
        lines.append(
            f"| `{answerer}` | `{w.get('embedding', '—')}` | `{mode}` | "
            f"{'включён' if w.get('verification') else 'выключен'} | {gate_note} | {reason} |"
        )

    lines += [
        "",
        "### Контрольный замер выбранных конфигураций на закрытой половине `holdout` (55 вопросов)",
        "",
        "| Часть | Ответчик | Эмбеддер | Режим | Источник | Вопросов | must_include | token_f1 | trap_refusal | false_refusal | судья faith. | судья compl. | Судья JSON ок |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected_rows = list(summary.get("holdout_selected") or [])
    reference_rows = list(summary.get("holdout_baseline_27_12_reference") or [])
    answerers_ordered = sorted({str(r.get("answerer") or "") for r in selected_rows + reference_rows})
    for answerer in answerers_ordered:
        for row in selected_rows:
            if row.get("answerer") == answerer:
                lines.append(_session_row_line("`holdout` (выбранный)", row))
        for row in reference_rows:
            if row.get("answerer") == answerer:
                lines.append(_session_row_line("`holdout` (эталон 27.12)", row, is_reference=True))

    lines += ["", "### Лучшие варианты `dev` каждого ответчика (для сравнения на тренировочной половине)", ""]
    for answerer, info in (sel.get("answerers") or {}).items():
        w = info.get("winner", {})
        lines += [
            f"- **`{answerer}`:** эмбеддер `{w.get('embedding')}`, режим `{w.get('prompt_profile')}`, "
            f"верификатор {'включён' if w.get('verification') else 'выключен'}"
            + (f" (`must_include` на `dev` = {_fmt(w.get('must_include'))})." if "must_include" in w else "."),
        ]

    stage3 = summary.get("stage3_grid") or {}
    grid_best = stage3.get("best") or (grid_report or {}).get("best")
    if grid_best:
        criterion = str(stage3.get("selection_criterion") or (grid_report or {}).get("selection_criterion") or "chunk_mrr")
        lines += [
            "",
            "### Перепрогон сетки разбиения шага 3.4 (только поиск на `dev`, без LLM)",
            "",
            f"- Критерий выбора: {criterion}.",
            "- Лучшая строка: "
            f"`chunk_size={grid_best.get('chunk_size')}`, `top_k={grid_best.get('top_k')}` — "
            f"`chunk_mrr = {_fmt(grid_best.get('chunk_mrr'))}`, `chunk_recall = {_fmt(grid_best.get('chunk_recall'))}`, "
            f"документный `mrr = {_fmt(grid_best.get('mrr'))}` (на одном документе потолок документного поиска = 1.0).",
        ]

    gemma = summary.get("gemma4") or {}
    lines += ["", "### Дополнительная проверка `gemma4` из другого семейства моделей", ""]
    status = gemma.get("status")
    if status == "ok" or status == "partial":
        if gemma.get("answerer_rows"):
            lines += [
                f"Ответчик `{gemma.get('model', 'gemma4:12b')}` на `dev` (`baseline`, эмбеддер `qwen3-embedding:0.6b`, судья `qwen3.5:27b`):",
                "",
                "| Роль | Ответчик | Судья | Вопросов | must_include | token_f1 | trap_refusal | false_refusal | судья faith. | судья compl. | Судья JSON ок |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in gemma["answerer_rows"]:
                s = r["summary"]
                n = int(s.get("samples", 0))
                lines.append(
                    f"| ответчик (`dev`) | `{r['answerer']}` | `{r['judge']}` | {n} | "
                    f"{_fmt(s.get('answer/must_include'))} | {_fmt(s.get('answer/token_f1'))} | "
                    f"{_fmt(s.get('hallucination/trap_refusal_rate'))} | {_fmt(s.get('hallucination/false_refusal_rate'))} | "
                    f"{_fmt(s.get('judge/faithfulness'))} | {_fmt(s.get('judge/completeness'))} | {n - int(r['judge_unparsed'])}/{n} |"
                )
            lines.append("")
        if gemma.get("judge_rows"):
            lines += [
                f"Кросс-семейный судья `{gemma.get('model', 'gemma4:12b')}` оценивал **те же самые** базовые ответы `4b` и `9b` на `dev`, что и судья `27b`:",
                "",
                "| Ответчик | Кросс-судья | Вопросов | судья faith. | судья compl. | Судья JSON ок |",
                "|---|---|---:|---:|---:|---:|",
            ]
            for r in gemma["judge_rows"]:
                s = r["summary"]
                n = int(s.get("samples", 0))
                lines.append(
                    f"| `{r['answerer']}` | `{r['judge']}` | {n} | "
                    f"{_fmt(s.get('judge/faithfulness'))} | {_fmt(s.get('judge/completeness'))} | "
                    f"{n - int(r['judge_unparsed'])}/{n} |"
                )
            lines.append("")
        if status == "partial":
            raw_errors = gemma.get("errors") or ["не все строки блока были получены"]
            err_text = "; ".join(str(e) for e in raw_errors) if isinstance(raw_errors, list) else str(raw_errors)
            lines.append(f"Часть шагов блока завершилась не полностью (`status = partial`): {err_text}.")
    else:
        lines.append(f"Блок не выполнен: статус `{status}` ({gemma.get('probe_error') or 'пропущен по настройке'}). Основные итоги `dev` и `holdout` сохранены до этого блока и не зависят от него.")

    lines.append("")
    return "\n".join(lines)


def _load_final_session_section(final_session_dir: Path | None) -> str:
    if final_session_dir is None:
        return ""
    summary_path = final_session_dir / "FINAL_SUMMARY.json"
    if not summary_path.is_file():
        return ""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest_path = final_session_dir / "session_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    grid_path = final_session_dir / "stage3_grid_dev" / "chunk_grid.json"
    grid = json.loads(grid_path.read_text(encoding="utf-8")) if grid_path.is_file() else None
    return build_final_session_section(summary, session_manifest=manifest, grid_report=grid)


def build_card(
    *,
    doc_bytes: bytes,
    dataset_bytes: bytes,
    holdout_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    final_session_section: str = "",
) -> str:
    doc_sha = _sha256_bytes(doc_bytes)
    dataset_sha = _sha256_bytes(dataset_bytes)
    holdout_table = _metrics_table(holdout_rows)
    dev_table = _metrics_table(dev_rows)
    lim_num = 8 if final_session_section else 7
    lic_num = 9 if final_session_section else 8
    return f"""---
pretty_name: LinuxCNC-RU-110
language:
  - ru
license: other
license_name: cc-by-4.0-and-gfdl-1.1-or-later
license_link: https://creativecommons.org/licenses/by/4.0/
task_categories:
  - question-answering
  - text-retrieval
tags:
  - rag
  - technical-documentation
  - russian
  - cnc
  - linuxcnc
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: dev
        path: data/dev.jsonl
      - split: holdout
        path: data/holdout.jsonl
  - config_name: full
    data_files:
      - split: full
        path: data/linuxcnc_ru_110.jsonl
---

# LinuxCNC-RU-110 (v2) — русскоязычный бенчмарк для проверки RAG по технической документации

**LinuxCNC-RU-110** — открытый проверочный набор из **110 вопросов на русском языке**
(**94 обычных** и **16 вопросов-ловушек**, у которых в документации нет ответа и правильное
поведение — честно сказать «не знаю / в документации нет сведений», а не выдумывать).

Набор создан для проверки систем «вопрос–ответ по документации» (**RAG** — когда программа
сначала находит нужный кусок инструкции, а потом языковая модель отвечает, опираясь на него).
Специальных знаний про RAG от пользователя набора не требуется: ниже объяснено, что лежит
в каждом файле и как запустить проверку.

## 1. Что внутри пакета

| Путь | Что это |
|---|---|
| `data/linuxcnc_ru_110.jsonl` | Все 110 вопросов одним файлом (перемешанный порядок, у каждой строки есть поле `split`) |
| `data/dev.jsonl` | Открытая часть `dev` — 55 вопросов (47 обычных + 8 ловушек) |
| `data/holdout.jsonl` | Закрытая контрольная часть `holdout` — 55 вопросов (47 обычных + 8 ловушек) |
| `documents/LinuxCNC_Getting_and_Running_10_pages.md` | Документ-источник, к которому заданы все вопросы (10 страниц разделов 1.3–1.4 документации LinuxCNC 2.9) |
| `LICENSES/BENCHMARK_LICENSE.md` | Подробные условия лицензий разметки и эталонных текстов |
| `LICENSES/GFDL-1.1.txt` | Полный официальный текст лицензии GNU FDL 1.1 |
| `LICENSES/README.md` | Карта лицензий репозитория-первоисточника и список внесённых в текст LinuxCNC изменений |
| `SHA256SUMS.txt` | Контрольные хеши SHA-256 всех файлов пакета — чтобы проверить, что ничего не повредилось при скачивании |

Файлы `.jsonl` — это обычный текстовый формат «один JSON-объект на строку»: его читает
и Python (`json.loads`), и библиотека `datasets` от Hugging Face.

## 2. Поля каждой записи

| Поле | Тип | Что означает простыми словами |
|---|---|---|
| `id` | строка | Постоянный номер вопроса (`lc01`–`lc110`). Порядок строк в файле перемешан, поэтому `id` не равен номеру строки |
| `question` | строка | Вопрос на русском языке |
| `reference_answer` | строка | Эталонный («правильный») ответ на русском. Для ловушек — образец вежливого отказа |
| `relevant_docs` | список строк | Имя файла-документа, где лежит ответ. Для обычных вопросов — `["LinuxCNC_Getting_and_Running_10_pages.md"]`, для ловушек — `[]` |
| `relevant_chunks` | список строк | Дословные кусочки-цитаты (пробы) из документа, которые должна найти система поиска. Проба — не привязанный к номеру кусок ID, а текст от 16 символов, поэтому разметка работает при любом размере нарезки текста. У ловушек `[]` |
| `must_include` | список строк | 2–4 ключевых факта (числа, команды, пути, короткие русские словосочетания), которые обязаны быть в правильном ответе. Каждый факт вручную сверен с `reference_answer`. У ловушек `[]` |
| `answerable` | `true` / `false` | `true` — на вопрос есть ответ в документе; `false` — это ловушка |
| `tags` | список строк | Метки темы и типа вопроса; у ловушек первый тег — `trap` |
| `benchmark_language` | строка | Язык вопроса и эталона (`ru`) |
| `source_sections` | список строк | Номера разделов исходного руководства (например `["1.3.7.1"]`); у ловушек `[]` |
| `split` | строка | `dev` или `holdout` — к какой части относится вопрос |

## 3. Зачем два раздела `dev` и `holdout` (и почему их не складывают в одну кучу)

Представьте подготовку к экзамену:

- **`dev` (55 вопросов)** — **задачник для тренировки**. По этим вопросам разработчик может
  подбирать настройки поиска, менять инструкции (промпты) для модели, включать или выключать
  дополнительные проверки и выбирать лучший вариант.
- **`holdout` (55 вопросов)** — **закрытый билет на выпускном экзамене**. Его не используют
  при настройке. Когда лучший вариант уже выбран на `dev`, систему один раз проверяют на
  `holdout`. Только такой результат показывает, как система справится с новыми вопросами,
  а не «зазубрила» ли она тренировочный сборник.

Правило честной отчётности: **метрики `dev` и `holdout` всегда показывают отдельно, а не
усредняют в одно число по 110 вопросам** — иначе настройка на `dev` завысила бы общий балл.

## 4. Происхождение документа и разметки

- **Источник:** *LinuxCNC Documentation 2.9* (версия `LinuxCNC V2.9.7-9-gd435482ad1, 22 Oct 2025`),
  официальный полный PDF: <https://linuxcnc.org/docs/2.9/pdf/LinuxCNC_Documentation.pdf>
  (SHA-256 полного PDF: `996de93388aea13fe5aebd232d6641410255d83f2df6f74755431e8a3196f5f2`).
- **Объём документа в пакете:** разделы **1.3–1.4** (страницы **61–70** полного PDF, нумерация
  страниц PDF-файла с 1) — *Getting LinuxCNC* и *Running LinuxCNC*: образы для скачивания,
  контрольные суммы, ядра реального времени, Debian и Raspberry Pi, Configuration Selector.
- **Как получен Markdown:** конвертация страниц PDF в Markdown без перевода самого исходного
  текста (удалены колонтитулы, таблицы приведены к `| ... |`, добавлены заголовки). Исходный
  текст на английском, а вопросы и эталоны — на русском: это специально проверяет, умеет ли
  система находить ответ в английской инструкции и отвечать на русском.
- **SHA-256 `documents/LinuxCNC_Getting_and_Running_10_pages.md` (с окончаниями строк LF):**
  `{doc_sha}`
- **SHA-256 `data/linuxcnc_ru_110.jsonl` (LF):** `{dataset_sha}`
- **Как составлены вопросы:** вручную, без генеративной модели (период 09.12–26.12.2026).
  Внешняя проверка разметки практикующими инженерами по ЧПУ **не проводилась** — она
  оставлена как задокументированное ограничение периода 1 решением от 27.12.2026 (см. «Ограничения» ниже).

## 5. Как проверить на наборе свою систему (краткий протокол)

1. Проиндексируйте (загрузите в поисковый индекс) **только файл**
   `documents/LinuxCNC_Getting_and_Running_10_pages.md` и никаких других файлов.
   Тогда внутреннее имя документа (`doc_id`) совпадёт с `relevant_docs`, и метрики поиска
   будут посчитаны правильно. Если проиндексировать папку с несколькими копиями или PDF
   с другим именем, сравнение по `relevant_docs` перестанет работать.
2. Настройку параметров (размер кусков текста, число найденных кусков `top_k`, текст
   инструкции модели, режим проверки ответа) делайте **только на `dev`**.
3. Финальный результат покажите **на `holdout`**, один раз для выбранного варианта.
   Показывайте `dev` и `holdout` раздельно.
4. Основные метрики (в коде проекта они считаются сами):
   - `retrieval/chunk_recall@k` и `retrieval/chunk_mrr` — нашёл ли поиск нужные куски текста
     (метрики чанков — более честные, чем поиск по одному файлу: найти один файл из одного
     файла тривиально);
   - `answer/must_include` — какая доля обязательных фактов из `must_include` присутствует
     в ответе (считается по 47 обычным вопросам половины; ложный отказ получает 0);
   - `hallucination/trap_refusal_rate` — доля ловушек, на которые система правильно отказалась
     отвечать (чем выше, тем лучше; максимум 1.0);
   - `hallucination/false_refusal_rate` — доля обычных вопросов, на которые система зря
     отказалась отвечать (чем ниже, тем лучше; минимум 0.0);
   - `citations/precision` — доля ссылок `[n]` в ответе, указывающих на действительно
     нужный документ (считается только по не-отказавшимся ответам, поэтому смотрите её
     вместе с `answer/answered_rate`).

### Пример запуска в репозитории проекта

Если у вас склонирован репозиторий <https://github.com/Voldemurik/URFU-PROTALANT> (тег `v1.1.7` или новее)
и установлен пакет (`pip install -e .`) с запущенной Ollama:

```bash
python scripts/validate_eval.py data/eval/linuxcnc_ru_110.jsonl --docs-root data/test_docs --min-samples 100 --min-traps 10
python scripts/run_server_matrix.py --pairs qwen3.5:4b=qwen3.5:27b --dataset data/eval/linuxcnc_ru_110.jsonl --split dev --output-dir reports/my_dev
python scripts/run_server_matrix.py --pairs qwen3.5:4b=qwen3.5:27b --dataset data/eval/holdout.jsonl --output-dir reports/my_holdout
```

## 6. Базовые результаты (27.12.2026, до итогового подбора настроек)

Чтобы у пользователей был ориентир («каков исходный базовый уровень»), ниже приведены измеренные
результаты базового режима `baseline` **без верификатора** на версии набора **v2**,
полученные 27.12.2026 на арендованном GPU-сервере (RTX 3090 24 ГБ, Ollama, код тега `v1.1.5`,
эмбеддер `qwen3-embedding:0.6b`, `chunk_size=900`, `chunk_overlap=150`, `top_k=5`).

- Отказы здесь уже пересчитаны детектором **`is_refusal` v3** (офлайн-пересчёт без повторного
  вызова моделей, исходные `report.json` проверены по SHA-256). Отметка `judge_unparsed = 0`
  означает, что судья вернул корректный JSON на всех 55 вопросах.
- Судья — LLM-судья (языковая модель оценивает ответ другой модели по контексту и эталону).
  Ниже есть связки с независимым судьёй `qwen3.5:27b` (другой весовой размер, без «самосуда»)
  и связка `4b → 9b`. Поля `judge/faithfulness` и `judge/completeness` усреднены по разобранным
  вердиктам.
- Общее среднее на 110 вопросов **намеренно не приводится** (см. раздел 3).

### Закрытая половина `holdout` (55 вопросов: 47 + 8 ловушек)

{holdout_table}

### Открытая половина `dev` (55 вопросов: 47 + 8 ловушек)

{dev_table}

Полные тексты ответов, вердиктов и подробный разбор — в репозитории:
`reports/server_matrix_2026_12_27/REPORT.md` и `docs/evaluation.md`.

{final_session_section}
## {lim_num}. Честные ограничения набора (что он НЕ измеряет)

1. **Один узкий источник.** Всего один 10-страничный фрагмент одного руководства (LinuxCNC 2.9,
   разделы 1.3–1.4). Набор не покрывает программирование G-кода, HAL, настройку осей, диагностику
   драйверов и не заменяет проверку на многотомной документации конкретного завода.
2. **Английский источник — русские вопросы.** Набор проверяет в том числе межъязыковой поиск
   (запрос на русском по английскому тексту). Чисто русскоязычные руководства планируется добавить
   в периоде 2 (этап 8.2) с проверкой лицензий.
3. **Разметка без внешнего ревью инженеров ЧПУ.** Вопросы, эталоны и факты `must_include`
   составлены вручную и проверены автоматическими скриптами (все факты входят
   в эталон, пробы `relevant_chunks` находятся в документе, CI-валидаторы), но **не
   рецензировались сторонними практикующими инженерами по станкам с ЧПУ** (оставлено
   как задокументированное ограничение периода 1 решением от 27.12.2026).
4. **Ограничение подстрочного сравнения `must_include`.** Факт засчитывается по вхождению
   подстроки (без учёта регистра, ё→е, десятичной запятой). Если вопрос содержит ловушку на
   устаревший термин (например `lc84` с дословной фразой `no longer maintained` из текста),
   модель может передать смысл своими словами и не попасть в точную строку факта — поэтому
   `must_include` всегда смотрят вместе с независимым судьёй и чтением примеров ответов.
5. **Метрики судьи — не процент выдумок.** `judge/hallucination_rate` в коде определён как
   `1 − judge/faithfulness` (средняя доля неподтверждённого контекстом смысла по шкале судьи),
   а не доля предложений с фактическими ошибками. Судья из того же семейства моделей, что и
   ответчик, может разделять его слепые зоны.

## {lic_num}. Лицензии и как ссылаться

Набор имеет **двойную лицензию** — это важно соблюдать при переразмещении:

- **Разметка набора** (формулировки вопросов, выбор фактов `must_include`, теги, разбиение
  `dev`/`holdout`, структура файлов) — **Creative Commons Attribution 4.0 International
  (CC BY 4.0)**, <https://creativecommons.org/licenses/by/4.0/>. Copyright (c) 2026 Voldemurik,
  TechDoc Assistant.
- **Эталонные ответы `reference_answer` и цитаты `relevant_chunks`** в части пересказа и цитирования
  документации LinuxCNC, а также **файл документа**
  `documents/LinuxCNC_Getting_and_Running_10_pages.md` — производные от документации LinuxCNC
  и распространяются под **GNU Free Documentation License 1.1 or later (GFDL-1.1-or-later)**,
  без неизменяемых разделов и текстов обложек.

При использовании и распространении сохраняйте уведомления об авторских правах LinuxCNC:
`Copyright (c) 2000-2020 LinuxCNC.org` и `Copyright (c) 2000-2022 LinuxCNC.org`, текст лицензии
`LICENSES/GFDL-1.1.txt` и указание внесённых изменений (подробнее — в `LICENSES/README.md`
и `LICENSES/BENCHMARK_LICENSE.md`). Исходный код скриптов проекта — под MIT (`LICENSE` в репозитории).

**Как указать источник (по CC BY 4.0):**

> LinuxCNC-RU-110 (v2), проект TechDoc Assistant, 2026. Источник: https://github.com/Voldemurik/URFU-PROTALANT .
> Разметка: CC BY 4.0. Эталонные тексты и фрагмент документации: производные от LinuxCNC Documentation 2.9 (LinuxCNC.org), GFDL-1.1-or-later. Изменения: [укажите свои изменения и дату].

Поле версии пакета сборки: `{__version__}`.
"""


def build_package(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    dataset: Path = DEFAULT_DATASET,
    holdout_dataset: Path = DEFAULT_HOLDOUT_DATASET,
    docs_root: Path = DEFAULT_DOCS_ROOT,
    document: Path = DEFAULT_DOCUMENT,
    report_dir: Path = DEFAULT_REPORT_DIR,
    final_session_dir: Path | None = None,
    make_zip: bool = True,
) -> Path:
    errors = validate(dataset, docs_root, min_samples=100, min_traps=10)
    if errors:
        raise ValueError("Валидация набора не прошла:\n" + "\n".join(errors))

    samples = load_dataset(dataset)
    dev_samples = [s for s in samples if s.split == "dev"]
    holdout_samples = [s for s in samples if s.split == "holdout"]
    answerable = sum(s.answerable for s in samples)
    traps = sum(not s.answerable for s in samples)
    if (len(samples), len(dev_samples), len(holdout_samples), answerable, traps) != (110, 55, 55, 94, 16):
        raise ValueError(
            f"Неожиданный состав набора: всего {len(samples)}, dev {len(dev_samples)}, "
            f"holdout {len(holdout_samples)}, обычных {answerable}, ловушек {traps} "
            "(ожидалось 110 / 55 / 55 / 94 / 16)"
        )
    holdout_file_samples = load_dataset(holdout_dataset)
    if [s.to_dict() for s in holdout_file_samples] != [s.to_dict() for s in holdout_samples]:
        raise ValueError(
            f"{holdout_dataset} не совпадает построчно со строками split='holdout' из {dataset}"
        )
    if not document.is_file():
        raise FileNotFoundError(f"Не найден документ-источник: {document}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _jsonl_bytes(items: list[EvalSample]) -> bytes:
        text = "".join(
            json.dumps(s.to_dict(), ensure_ascii=False) + "\n" for s in items
        )
        return text.encode("utf-8")

    full_bytes = _jsonl_bytes(samples)
    _write_lf_bytes(out_dir / "data" / "linuxcnc_ru_110.jsonl", full_bytes)
    _write_lf_bytes(out_dir / "data" / "dev.jsonl", _jsonl_bytes(dev_samples))
    _write_lf_bytes(out_dir / "data" / "holdout.jsonl", _jsonl_bytes(holdout_samples))

    doc_bytes = document.read_bytes().replace(b"\r\n", b"\n")
    _write_lf_bytes(out_dir / "documents" / document.name, doc_bytes)

    repo_root = Path(__file__).resolve().parents[1]
    _write_lf_bytes(
        out_dir / "LICENSES" / "BENCHMARK_LICENSE.md",
        (repo_root / "data" / "eval" / "BENCHMARK_LICENSE.md").read_bytes(),
    )
    _write_lf_bytes(
        out_dir / "LICENSES" / "GFDL-1.1.txt",
        (repo_root / "LICENSES" / "GFDL-1.1.txt").read_bytes(),
    )
    _write_lf_bytes(
        out_dir / "LICENSES" / "README.md",
        (repo_root / "LICENSES" / "README.md").read_bytes(),
    )

    holdout_rows = _load_v3_rows(report_dir / "holdout")
    dev_rows = _load_v3_rows(report_dir / "dev")
    card = build_card(
        doc_bytes=doc_bytes,
        dataset_bytes=full_bytes,
        holdout_rows=holdout_rows,
        dev_rows=dev_rows,
        final_session_section=_load_final_session_section(final_session_dir),
    )
    _write_lf_text(out_dir / "README.md", card)

    sums: list[str] = []
    for file in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        rel = file.relative_to(out_dir).as_posix()
        sums.append(f"{_sha256_bytes(file.read_bytes())}  {rel}")
    _write_lf_text(out_dir / "SHA256SUMS.txt", "\n".join(sums) + "\n")

    if make_zip:
        zip_path = out_dir.parent / f"{out_dir.name}.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(p for p in out_dir.rglob("*") if p.is_file()):
                arcname = f"{out_dir.name}/{file.relative_to(out_dir).as_posix()}"
                zf.write(file, arcname)
        return zip_path
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="полный JSONL набора (110 строк)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="куда собрать папку пакета (по умолчанию dist/linuxcnc-ru-110-v2)")
    parser.add_argument("--no-zip", action="store_true", help="не создавать ZIP-архив рядом с папкой")
    parser.add_argument(
        "--final-session-dir",
        type=Path,
        default=DEFAULT_FINAL_SESSION_DIR,
        help="папка итогового сеанса с FINAL_SUMMARY.json для добавления блока в карточку (если папки/файла нет — блок пропускается)",
    )
    parser.add_argument(
        "--no-final-session",
        action="store_true",
        help="не добавлять блок итогового сеанса в карточку даже при наличии FINAL_SUMMARY.json",
    )
    args = parser.parse_args(argv)
    result = build_package(
        out_dir=args.out_dir,
        dataset=args.dataset,
        final_session_dir=None if args.no_final_session else args.final_session_dir,
        make_zip=not args.no_zip,
    )
    print(f"Готово: {result}")
    print("Публикация на Hugging Face Datasets / Zenodo этим скриптом не выполняется — она делается с учётной записи на платформе.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
