#!/usr/bin/env python3
"""Офлайн-пересчёт метрик отказов и ссылок детектором ``is_refusal`` v3 (1.1.6).

Не обращается к Ollama и не вызывает никакие модели: читает уже сохранённые
``summary.json`` и ``pairs/*/report.json`` прогонов ``scripts/run_server_matrix.py``.
Рядом с ``summary.json`` создаёт ``summary_is_refusal_v3.json`` и
``summary_is_refusal_v3.md`` — исходные файлы никогда не изменяются.

Что пересчитывается текущим ``prompts.is_refusal`` (v3):
* флаги ``refused`` / ``raw_refused`` / ``refusal_correct`` каждой строки;
* ``cited_docs``, ``citation_precision``, ``citation_recall`` (для строк, которые
  перешли из отказа в ответ: в бою у отказов ссылки обнуляются в ``rag.py``);
* сводка ``EvalReport.aggregate()`` — ровно тем агрегатором, что и в бою.

Что НЕ меняется: тексты ответов, ``token_f1``, ``must_include_coverage``, метрики
поиска, ``latency_s`` и вердикты LLM-судьи (судья видит вопрос, контекст, эталон и
текст ответа, но не флаг ``refused``).

``relevant_docs`` для точного пересчёта ссылок берутся из JSONL датасета по точному
совпадению пары ``(sample_id, question)``. По умолчанию ищутся все ``data/eval/*.jsonl``;
можно передать свои файлы через ``--dataset``. Для строк с неизменным флагом ``refused``
работает встроенный самотест: пересчитанные ``cited_docs`` и метрики ссылок обязаны
совпасть с сохранёнными в ``report.json``, иначе скрипт падает с ошибкой.

Пример:
    python scripts/recalculate_is_refusal_v3.py \
        reports/server_matrix_2026_12_27/holdout \
        reports/server_matrix_2026_12_27/dev
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from techdoc_assistant import __version__
from techdoc_assistant.documents import Chunk
from techdoc_assistant.evaluation import metrics as m
from techdoc_assistant.evaluation.runner import EvalReport, SampleResult
from techdoc_assistant.prompts import is_refusal
from techdoc_assistant.rag import _extract_citations

_ALLOWED_ITEM_FIELDS = {f.name for f in fields(SampleResult)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_relevant_docs_map(dataset_paths: list[Path]) -> dict[tuple[str, str], list[str]]:
    mapping: dict[tuple[str, str], list[str]] = {}
    for path in dataset_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            key = (str(obj["id"]), str(obj["question"]))
            docs = list(obj.get("relevant_docs", []))
            if key in mapping and mapping[key] != docs:
                raise ValueError(f"Конфликт relevant_docs для вопроса {key[0]} в {path}")
            mapping[key] = docs
    return mapping


def _extract_cited_docs(text: str, retrieved_chunks: list[str]) -> list[str]:
    chunks = [
        Chunk(
            chunk_id=cid,
            doc_id=cid.rsplit("#", 1)[0],
            source="",
            text="",
            position=i,
        )
        for i, cid in enumerate(retrieved_chunks)
    ]
    cited: list[str] = []
    for c in _extract_citations(text, chunks):
        if c.doc_id not in cited:
            cited.append(c.doc_id)
    return cited


def _recalc_item(
    row: dict[str, Any],
    relevant_map: dict[tuple[str, str], list[str]],
    run_dir: Path,
) -> tuple[SampleResult, dict[str, Any] | None]:
    clean = {k: v for k, v in row.items() if k in _ALLOWED_ITEM_FIELDS}
    item = SampleResult(**clean)
    old_refused = item.refused
    new_refused = is_refusal(item.answer)

    item.refused = new_refused
    if item.raw_answer:
        item.raw_refused = is_refusal(item.raw_answer)
    item.refusal_correct = new_refused if not item.answerable else not new_refused

    key = (item.sample_id, item.question)
    if new_refused:
        item.cited_docs = []
        item.citation_precision = 0.0
        item.citation_recall = 0.0
    elif not old_refused:
        # Статус не изменился и отказа не было: ссылки в report.json остаются в силе.
        # Для самотеста проверяем, что независимое восстановление по [n] даёт то же самое.
        recomputed_cited = _extract_cited_docs(item.answer, item.retrieved_chunks)
        if recomputed_cited != item.cited_docs:
            raise AssertionError(
                f"{run_dir} {item.sample_id}: самотест cited_docs не прошёл: "
                f"{recomputed_cited} != {item.cited_docs}"
            )
    else:
        # Перешла из отказа в ответ: в исходном прогоне cited_docs были обнулены.
        if key not in relevant_map:
            raise ValueError(
                f"Не найден relevant_docs для {key[0]} ({run_dir}) — передайте JSONL через --dataset"
            )
        relevant = relevant_map[key]
        cited = _extract_cited_docs(item.answer, item.retrieved_chunks)
        item.cited_docs = cited
        item.citation_precision = m.citation_precision(cited, relevant)
        item.citation_recall = m.citation_recall(cited, relevant)

    change = None
    if old_refused != new_refused:
        change = {
            "sample_id": item.sample_id,
            "answerable": item.answerable,
            "was_refused_v2": old_refused,
            "now_refused_v3": new_refused,
            "must_include_coverage": item.must_include_coverage,
            "token_f1": item.token_f1,
            "cited_docs": item.cited_docs,
            "question": item.question,
            "answer": item.answer,
        }
    return item, change


def recalculate_dir(run_dir: Path, relevant_map: dict[tuple[str, str], list[str]]) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    old_pairs = summary.get("pairs", [])
    if not old_pairs:
        raise ValueError(f"В {summary_path} нет непустого списка pairs")

    new_rows: list[dict[str, Any]] = []
    all_changes: list[dict[str, Any]] = []

    for old_row in old_pairs:
        report_path = run_dir / "pairs" / Path(old_row["report_json"]).parent.name / "report.json"
        if not report_path.is_file():
            report_path = Path(old_row["report_json"])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rel_rows = report.get("results") or report.get("items") or []

        results: list[SampleResult] = []
        pair_changes: list[dict[str, Any]] = []
        for raw_item in rel_rows:
            item, change = _recalc_item(raw_item, relevant_map, run_dir)
            results.append(item)
            if change is not None:
                change["answerer"] = old_row["answerer"]
                change["judge"] = old_row["judge"]
                pair_changes.append(change)

        agg = EvalReport(results=results, config=report.get("config", {})).aggregate()
        unparsed = sum(1 for r in results if not (r.judge and r.judge.get("parsed")))
        new_rows.append(
            {
                "answerer": old_row["answerer"],
                "judge": old_row["judge"],
                "summary": agg,
                "judge_unparsed": unparsed,
                "source_report_json": report_path.relative_to(run_dir).as_posix(),
                "source_report_sha256": _sha256(report_path),
            }
        )
        all_changes.extend(pair_changes)

    payload = {
        "recalculation": "is_refusal v3 (офлайн, без вызова LLM)",
        "package_version": __version__,
        "source_summary_sha256": _sha256(summary_path),
        "pairs": new_rows,
        "changed_items": all_changes,
    }
    (run_dir / "summary_is_refusal_v3.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    _write_md(run_dir / "summary_is_refusal_v3.md", old_pairs, new_rows, all_changes)
    return payload


def _fmt(val: Any) -> str:
    return f"{val:.3f}" if isinstance(val, float) else str(val)


def _write_md(
    path: Path,
    old_pairs: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    changes: list[dict[str, Any]],
) -> None:
    lines = [
        "# Офлайн-пересчёт `is_refusal` v3 (без повторного запуска моделей)",
        "",
        "Детектор отказов `is_refusal` до версии 1.1.6 помечал как отказ содержательные ответы на вопросы "
        "«да/нет», начинающиеся с «Нет, …» рядом со словом «документация» (например, «Нет, в документации "
        "указано…»). В `is_refusal` v3 (1.1.6) «Нет,» с запятой после слова — это ответ на вопрос «да/нет», "
        "а не конструкция отсутствия; связка «нет» + слово-источник засчитывается как отказ только без "
        "запятой сразу после «нет» и без запятой/точки с запятой между «нет» и источником (поэтому "
        "«В документации нет IP-адреса…» остаётся отказом).",
        "",
        "Исходные `summary.json` и `report.json` не изменялись. Судья (`judge/*`), `token_f1`, "
        "`must_include` и метрики поиска **не меняются** (судья не видит флаг `refused`, а `token_f1` и "
        "`must_include` в агрегаторе считаются по всем отвечаемым вопросам независимо от отказа). "
        "Меняются только `false_refusal`, `answered` и `citations/*` (последние — из-за того, что у "
        "старых отказов ссылки в `cited_docs` обнулялись).",
        "",
        "| Рабочая модель | Судья | false_refusal v2 (сервер) | false_refusal v3 (пересчёт) | answered v2 | answered v3 | cit. P v2 | cit. P v3 | judge faith. (без изм.) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for old_row, new_row in zip(old_pairs, new_rows, strict=True):
        os = old_row["summary"]
        ns = new_row["summary"]
        lines.append(
            f"| {old_row['answerer']} | {old_row['judge']} | "
            f"{_fmt(os.get('hallucination/false_refusal_rate'))} | "
            f"{_fmt(ns.get('hallucination/false_refusal_rate'))} | "
            f"{_fmt(os.get('answer/answered_rate'))} | {_fmt(ns.get('answer/answered_rate'))} | "
            f"{_fmt(os.get('citations/precision'))} | {_fmt(ns.get('citations/precision'))} | "
            f"{_fmt(ns.get('judge/faithfulness'))} |"
        )

    lines += ["", "## Строки, у которых изменился флаг `refused`", ""]
    if not changes:
        lines.append("Ни одной строки не изменилось — пересчитанные доли равны исходным.")
    seen: set[tuple[str, str]] = set()
    for ch in changes:
        dedup_key = (ch["answerer"], ch["sample_id"])
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        direction = "отказ → ответ" if ch["was_refused_v2"] and not ch["now_refused_v3"] else "ответ → отказ"
        lines += [
            f"### `{ch['sample_id']}` (рабочая модель {ch['answerer']}): {direction}",
            "",
            f"- Вопрос: {ch['question']}",
            f"- `must_include` = {ch['must_include_coverage']:.3f}, `token_f1` = {ch['token_f1']:.3f}",
            f"- Восстановленные ссылки `cited_docs`: {ch['cited_docs']}",
            f"- Ответ дословно: «{ch['answer']}»",
            "",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dirs", nargs="+", type=Path, help="папки прогонов с summary.json и pairs/")
    parser.add_argument(
        "--dataset",
        action="append",
        type=Path,
        default=None,
        help="JSONL датасета для relevant_docs (можно несколько; по умолчанию data/eval/*.jsonl)",
    )
    args = parser.parse_args()
    datasets = args.dataset if args.dataset else sorted(Path("data/eval").glob("*.jsonl"))
    relevant_map = load_relevant_docs_map(datasets)
    for d in args.run_dirs:
        payload = recalculate_dir(d, relevant_map)
        n_changes = len(payload["changed_items"])
        print(f"{d}: пересчитано связок {len(payload['pairs'])}, изменено флагов refused: {n_changes}")
        for row in payload["pairs"]:
            s = row["summary"]
            print(
                f"  {row['answerer']} → {row['judge']}: "
                f"false_refusal={s.get('hallucination/false_refusal_rate', 0):.4f}, "
                f"answered={s.get('answer/answered_rate', 0):.4f}, "
                f"cit_P={s.get('citations/precision', 0):.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
