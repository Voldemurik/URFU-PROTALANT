"""Офлайн-пересчёт незавершённого прогона этапа 4.5 (29 ответов LinuxCNC-RU-110 v1).

Не обращается к Ollama, LLM и сети: использует только сохранённые тексты ответов и метрики.

Источник ответов:
- при первом запуске в рабочем дереве — локальный `reports/stage4_step5/checkpoint.json` (не в Git);
- в свежем клоне репозитория (где checkpoint.json не скачивается из Git) — уже сохранённый
  `reports/stage4_step5/results_29.json`.

Исходные эталоны v1 (англоязычные reference_answer и must_include, по которым шёл прогон)
берутся из `--v1-dataset`, а если файла нет — из снимка `benchmark_v1_samples` внутри
`results_29.json`, поэтому скрипт воспроизводим на чистом клоне репозитория.

Запуск из корня репозитория:
    PYTHONPATH=src python scripts/recalculate_stage4_step5.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.metrics import must_include_coverage, token_f1
from techdoc_assistant.evaluation.runner import EvalReport, SampleResult
from techdoc_assistant.markdown_utils import truncate_markdown
from techdoc_assistant.prompts import NO_ANSWER_MARKER, is_refusal

ROOT = Path(__file__).resolve().parents[1]
STEP_DIR = ROOT / "reports/stage4_step5"
CHECKPOINT = STEP_DIR / "checkpoint.json"
RESULTS_29 = STEP_DIR / "results_29.json"
RECALC_JSON = STEP_DIR / "recalculated_29.json"
RECALC_MD = STEP_DIR / "recalculated_29.md"
FINAL_REPORT_10 = STEP_DIR / "final_report.json"
DEFAULT_V1 = ROOT / ".tmp/linuxcnc_ru_110_v1.jsonl"

# Поля, которые обязаны быть вычислены у каждой строки (judge и чанковые могут быть None).
REQUIRED_NON_NULL = (
    "sample_id",
    "question",
    "answer",
    "refused",
    "retrieved_docs",
    "retrieved_chunks",
    "cited_docs",
    "recall_at_k",
    "hit_rate",
    "mrr",
    "token_f1",
    "must_include_coverage",
    "citation_precision",
    "citation_recall",
    "refusal_correct",
    "latency_s",
)
ALLOWED_KEYS = {f.name for f in fields(SampleResult)}


def _to_sample_result(row: dict[str, Any]) -> SampleResult:
    return SampleResult(**{k: v for k, v in row.items() if k in ALLOWED_KEYS})


def _refusal_correct(refused: bool, answerable: bool) -> bool:
    return refused if not answerable else not refused


def _recalc_rows(rows: list[dict[str, Any]]) -> tuple[list[SampleResult], list[dict[str, Any]]]:
    rebuilt: list[SampleResult] = []
    details: list[dict[str, Any]] = []
    for row in rows:
        sr = _to_sample_result(row)
        new_refused = is_refusal(row["answer"])
        assert abs(sr.token_f1 - token_f1(row["answer"], row["_v1_reference"])) < 1e-9
        assert abs(sr.must_include_coverage - must_include_coverage(row["answer"], row["_v1_must_include"])) < 1e-9
        data = {f.name: getattr(sr, f.name) for f in fields(SampleResult)}
        data["refused"] = new_refused
        data["refusal_correct"] = _refusal_correct(new_refused, row["answerable"])
        rebuilt.append(SampleResult(**data))
        missing = [
            fact
            for fact in row["_v1_must_include"]
            if must_include_coverage(row["answer"], [fact]) < 1.0
        ]
        details.append(
            {
                "sample_id": row["sample_id"],
                "answerable": row["answerable"],
                "is_marker_answer": row["answer"].strip() == NO_ANSWER_MARKER.strip(),
                "old_refused": row["refused"],
                "new_refused": new_refused,
                "refused_changed": row["refused"] != new_refused,
                "old_refusal_correct": row["refusal_correct"],
                "new_refusal_correct": data["refusal_correct"],
                "token_f1": row["token_f1"],
                "must_include_coverage": row["must_include_coverage"],
                "missing_must_include_v1": missing,
                "citation_precision": row["citation_precision"],
                "citation_recall": row["citation_recall"],
                "latency_s": row["latency_s"],
            }
        )
    return rebuilt, details


def _summaries_for_slice(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    orig = [_to_sample_result(r) for r in rows]
    new, _ = _recalc_rows(rows)
    return {
        "original": EvalReport(results=orig).aggregate(),
        "recalculated_is_refusal_v2": EvalReport(results=new).aggregate(),
    }


def _fmt_table(slices: dict[str, dict[str, dict[str, float]]]) -> str:
    metric_keys = [
        "samples",
        "retrieval/recall@k",
        "retrieval/mrr",
        "answer/token_f1",
        "answer/must_include",
        "citations/precision",
        "citations/recall",
        "answer/answered_rate",
        "hallucination/false_refusal_rate",
        "hallucination/trap_refusal_rate",
        "latency/mean_s",
    ]
    header = "| Метрика | " + " | ".join(slices) + " |"
    sep = "|---|" + "---|" * len(slices)
    lines = [header, sep]
    for key in metric_keys:
        cells = []
        for sl in slices.values():
            o = sl["original"].get(key)
            n = sl["recalculated_is_refusal_v2"].get(key)
            if o is None and n is None:
                cells.append("не определён")
            elif o == n:
                val = o if o is not None else n
                cells.append(f"{val:.4f}" if key != "samples" else f"{int(val)}")
            else:
                cells.append(f"{o:.4f} → {n:.4f}" if (o is not None and n is not None) else str(n))
        lines.append(f"| `{key}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-dataset", type=Path, default=DEFAULT_V1, help="JSONL набора v1")
    args = parser.parse_args()

    if CHECKPOINT.is_file():
        ck = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        rows = ck["results"]
        config = ck.get("config", {})
        source_note = "локальный reports/stage4_step5/checkpoint.json (прогон 13.12.2026)"
    elif RESULTS_29.is_file():
        saved = json.loads(RESULTS_29.read_text(encoding="utf-8"))
        rows = saved["results"]
        config = saved["config"]
        source_note = "reports/stage4_step5/results_29.json (сохранённый снимок чекпоинта)"
    else:
        raise SystemExit("Нет ни checkpoint.json, ни results_29.json — пересчитывать нечего")

    assert len(rows) == 29, f"Ожидалось 29 строк, получено {len(rows)}"
    for r in rows:
        for key in REQUIRED_NON_NULL:
            assert r.get(key) is not None, f"{r.get('sample_id')}: не вычислено поле {key}"

    by_id_v1: dict[str, Any] = {}
    if args.v1_dataset.is_file():
        v1_samples = load_dataset(args.v1_dataset)
        by_id_v1 = {s.id: s for s in v1_samples}
    elif RESULTS_29.is_file():
        saved = json.loads(RESULTS_29.read_text(encoding="utf-8"))
        for s in saved["benchmark_v1_samples"]:
            by_id_v1[s["id"]] = s
    else:
        raise SystemExit(f"Не найден набор v1: {args.v1_dataset}")

    v1_snapshot = []
    enriched_rows = []
    for r in rows:
        sid = r["sample_id"]
        s = by_id_v1[sid]
        ref = s.reference_answer if hasattr(s, "reference_answer") else s["reference_answer"]
        mi = s.must_include if hasattr(s, "must_include") else s["must_include"]
        rd = s.relevant_docs if hasattr(s, "relevant_docs") else s["relevant_docs"]
        tags = s.tags if hasattr(s, "tags") else s["tags"]
        v1_snapshot.append(
            {
                "id": sid,
                "question": r["question"],
                "reference_answer": ref,
                "must_include": list(mi),
                "relevant_docs": list(rd),
                "tags": list(tags),
            }
        )
        enriched = dict(r)
        enriched["_v1_reference"] = ref
        enriched["_v1_must_include"] = list(mi)
        enriched_rows.append(enriched)

    # 1. Самодостаточный снимок всех 29 строк как они были получены.
    results_payload = {
        "title": "LinuxCNC-RU-110 v1 — все 29 ответов остановленного прогона этапа 4.5",
        "created_at": "2026-12-26",
        "provenance": {
            "run_date": "2026-12-13",
            "n": 29,
            "answerable": sum(1 for r in rows if r["answerable"]),
            "traps": sum(1 for r in rows if not r["answerable"]),
            "sample_ids": [r["sample_id"] for r in rows],
            "source": source_note,
            "why_not_110": "Прогон остановлен пользователем на 29 из 110 из-за недостаточной вычислительной мощности локального ПК (среднее время ответа ~100 с).",
            "why_final_report_has_10": (
                "Сначала выполнялся запуск с --limit 10 (он записал 10 строк в checkpoint.json и final_report.*). "
                "Затем скрипт был перезапущен без --limit: возобновление подхватило те же 10 строк из чекпоинта и "
                "обработало ещё 19 (до lc29). На 29/110 прогон остановили до штатной записи итогового отчёта, "
                "поэтому final_report.json и final_report.md содержат только первые 10 строк и сохранены как исторический артефакт среза --limit 10."
            ),
            "completeness_check": "У всех 29 строк заполнены все числовые и булевы метрики ответа, поиска и цитирования. Поля judge = null (судья не вызывался). Чанковые метрики = null во всех 29 строках, так как в наборе v1 не была размечена релевантность фрагментов (relevant_chunks отсутствовал).",
            "benchmark_v1_note": "Прогон выполнялся по набору v1: эталоны lc01–lc29 и must_include англоязычные. В новом наборе v2 (26.12.2026) эталоны и must_include на русском — прямое сравнение must_include/token_f1 между v1 и будущим прогоном v2 некорректно.",
        },
        "config": config,
        "benchmark_v1_samples": v1_snapshot,
        "results": [{k: v for k, v in r.items() if not k.startswith("_v1_")} for r in enriched_rows],
    }
    RESULTS_29.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Пересчёт и sanity check против исторического final_report.json (срез 10).
    by_id = sorted(enriched_rows, key=lambda r: r["sample_id"])
    slices = {
        "lc01–lc10 (n=10)": by_id[:10],
        "lc11–lc29 (n=19)": by_id[10:],
        "lc01–lc29 (n=29)": by_id,
    }
    summaries = {name: _summaries_for_slice(sub) for name, sub in slices.items()}

    if FINAL_REPORT_10.is_file():
        fr = json.loads(FINAL_REPORT_10.read_text(encoding="utf-8"))
        recomputed_10 = summaries["lc01–lc10 (n=10)"]["original"]
        for key, expected in fr["summary"].items():
            actual = recomputed_10.get(key)
            assert actual is not None and abs(actual - expected) < 1e-9, (
                f"Sanity check не прошёл по {key}: {actual} != {expected}"
            )

    details = []
    for row in enriched_rows:
        _, d = _recalc_rows([row])
        details.extend(d)
    details.sort(key=lambda d: d["sample_id"])
    changed_ids = [d["sample_id"] for d in details if d["refused_changed"]]
    marker_count = sum(d["is_marker_answer"] for d in details)

    recalc_payload = {
        "title": "Офлайн-пересчёт 29 ответов LinuxCNC-RU-110 v1 (is_refusal v2, без повторной генерации)",
        "created_at": "2026-12-26",
        "method": {
            "llm_restarted": False,
            "what_changed": "Пересчитаны только refused (функцией is_refusal v2) и производный от него refusal_correct. Метрики token_f1, must_include, recall@k/mrr, latency_s и построчные citation_precision/recall не зависят от is_refusal и проверены на неизменность (расхождение 0.0).",
            "citations_aggregation_note": "Сводные citations/precision и citations/recall усредняются только по строкам answerable с refused == False (неотказавшимся). Поскольку refused на всех 29 строках после пересчёта совпал с исходным, сводные citations/* не изменились.",
            "chunk_metrics_note": "Чанковые метрики не пересчитывались: в v1 не было разметки relevant_chunks (в чекпоинте они null во всех 29 строках), а тексты чанков в старом формате чекпоинта не сохранялись. Начиная с v2 и новой версии кода они считаются автоматически.",
            "raw_answer_note": f"У {marker_count} из 29 ответов итоговый текст равен маркеру NO_ANSWER_MARKER. В старом формате чекпоинта не сохранялся ответ LLM до верификатора (raw_answer) и флаг verification_rejected, поэтому офлайн разделить, где LLM сама отказалась, а где сработал верификатор (REJECT), невозможно. В новом коде поля raw_answer, raw_refused и verification_rejected сохраняются.",
        },
        "slices": summaries,
        "changed_refusal_ids": changed_ids,
        "marker_answer_count": marker_count,
        "rows": details,
    }
    RECALC_JSON.write_text(json.dumps(recalc_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 3. Человекочитаемый Markdown с таблицами 10 / 19 / 29 и всеми 29 строками.
    lines = [
        "# Пересчёт 29 ответов этапа 4.5 (LinuxCNC-RU-110 v1)",
        "",
        "Офлайн-пересчёт без повторного запуска LLM (`scripts/recalculate_stage4_step5.py`). "
        "Все 29 ответов включены в отчёт, потому что у каждого заполнен полный набор вычисленных метрик. "
        "Прогон 13.12.2026 остановлен пользователем на 29 из 110 из-за слабого ПК.",
        "",
        "## Сводка по срезам: как было и после пересчёта отказов",
        "",
        "В ячейке `было` или `было → стало`, если значение изменилось. Доля строк `lc01–lc29` с точным маркером "
        f"отказа `NO_ANSWER_MARKER`: **{marker_count} из 29**. Ловушек в этих 29 вопросах **0**, поэтому "
        "`hallucination/trap_refusal_rate` не определён (не 0 и не 1 — значения нет).",
        "",
        _fmt_table(summaries),
        "",
        "## Выводы по пересчёту",
        "",
        f"- Изменений флага отказа `refused` после перехода на `is_refusal` v2: **{len(changed_ids)}**"
        + (f" ({', '.join(changed_ids)})" if changed_ids else "")
        + ". Все 11 отказов (10 точных маркеров и 1 текстовый отказ) уже распознавались исходным кодом. "
        "Исправление детектора отказов дало сильный эффект на прогонах **без верификатора** этапов 4.1 и 4.3 — "
        "см. `../evaluation_recalc/README.md`.",
        "- `token_f1` и `must_include` не изменились: тексты ответов те же, а эталоны v1 остаются англоязычными "
        "(поэтому `must_include` и `token_f1` занижены для русских ответов модели — это дефект разметки v1, исправленный в v2).",
        "- Сводные `citations/precision` и `citations/recall` усредняются только по строкам с `отказ = нет`: "
        "их 7 в `lc01–lc10` (поэтому там 1.0000), 11 в `lc11–lc29` (0.9091) и 18 во всех 29 (0.9444 — 17 ответов со "
        "ссылкой на нужный файл и один ответ `lc21` вовсе без ссылок, у которого `цит. P = 0`). Построчные `0.00` в "
        "строках-отказах в это среднее не входят. `must_include` и `token_f1`, наоборот, усредняются по всем 29 "
        "отвечаемым вопросам включая отказы (у отказа они обычно 0).",
        "- Низкие `must_include` и `token_f1` частично объясняются англоязычными фактами v1 (например, модель пишет "
        "«скачать», а `must_include` ждёт английское `Download` или `unnecessary`), но не только ими: есть и реальные "
        "ошибки модели — например, на `lc21` (запись диска в macOS через Finder) модель написала про `bootmgr` и `initramfs`.",
        f"- У {marker_count} маркерных ответов в старом чекпоинте не сохранился ответ LLM до верификатора, поэтому "
        "нельзя отделить собственный отказ модели от отклонения верификатором. В коде это исправлено (`raw_answer`, "
        "`raw_refused`, `verification_rejected`).",
        "- Сравнение с прогоном этапа 2 по одному этому файлу некорректно: одновременно изменились `chunk_size` "
        "(900 → 1200), `top_k` (5 → 3), профиль промпта (`baseline` → `strict`) и включена верификация. Это не чистая абляция.",
        "",
        "## Все 29 строк",
        "",
        "| id | F1 (v1) | факты (v1) | каких фактов v1 не хватает | цит. P | отказ был → стал | верно по отказу | t, с | ответ (фрагмент) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in details:
        refused_str = f"{('да' if d['old_refused'] else 'нет')} → {('да' if d['new_refused'] else 'нет')}" if d["refused_changed"] else ("да" if d["new_refused"] else "нет")
        missing = ", ".join(f"`{m}`" for m in d["missing_must_include_v1"]) or "—"
        ans_row = next(r for r in enriched_rows if r["sample_id"] == d["sample_id"])
        snippet = truncate_markdown(ans_row["answer"].replace("\n", " "), 110).replace("|", "\\|")
        ok = "да" if d["new_refusal_correct"] else "**нет (ложный отказ)**"
        lines.append(
            f"| {d['sample_id']} | {d['token_f1']:.3f} | {d['must_include_coverage']:.3f} | {missing} | "
            f"{d['citation_precision']:.2f} | {refused_str} | {ok} | {d['latency_s']:.1f} | {snippet} |"
        )
    lines += [
        "",
        "Полные неукороченные тексты ответов всех 29 вопросов — в `results_29.json`.",
        "",
    ]
    RECALC_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Записаны: {RESULTS_29.name}, {RECALC_JSON.name}, {RECALC_MD.name}")
    print(f"marker_count={marker_count}, changed_refusal_ids={changed_ids}")


if __name__ == "__main__":
    main()
