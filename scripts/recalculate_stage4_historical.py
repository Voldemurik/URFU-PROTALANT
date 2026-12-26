"""Офлайн-пересчёт отказов для сохранённых JSON этапов 4.1–4.3 (без запуска LLM).

Пересчитывает `is_refusal` (v2) на сохранённых итоговых текстах ответов семи файлов:
- `reports/stage4_step1/model_*.json` (2 файла, LLM через Ollama, судья не вызывался);
- `reports/stage4_step2/embedding_*.json` (2 файла, офлайн `ExtractiveLLM` — склейка фрагментов);
- `reports/stage4_step3/anti_*.json` (3 файла, LLM через Ollama; судья не вызывался).

Пишет `reports/evaluation_recalc/recalculated_historical.json` и `README.md`.
Исходные JSON не изменяются: они сохраняют числа исходного прогона.
"""

from __future__ import annotations

import json
import re
from dataclasses import fields
from pathlib import Path
from typing import Any

from techdoc_assistant.evaluation import metrics as m
from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.runner import EvalReport, SampleResult
from techdoc_assistant.markdown_utils import truncate_markdown
from techdoc_assistant.prompts import NO_ANSWER_MARKER, is_refusal

# Тот же шаблон, что и _CITATION_RE в techdoc_assistant/rag.py.
_CITATION_RE = re.compile(r"\[(\d{1,3})\]")


def recover_cited_docs(answer_text: str, retrieved_chunks: list[str]) -> list[str]:
    """Восстанавливает cited_docs по [n] в тексте и упорядоченным retrieved_chunks (doc_id#idx)."""
    seen_numbers: set[int] = set()
    cited: list[str] = []
    for match in _CITATION_RE.finditer(answer_text):
        number = int(match.group(1))
        if number in seen_numbers or not (1 <= number <= len(retrieved_chunks)):
            continue
        seen_numbers.add(number)
        doc_id = retrieved_chunks[number - 1].rsplit("#", 1)[0]
        if doc_id not in cited:
            cited.append(doc_id)
    return cited

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/evaluation_recalc"
ALLOWED_KEYS = {f.name for f in fields(SampleResult)}

KEYS = [
    "answer/must_include",
    "answer/token_f1",
    "hallucination/false_refusal_rate",
    "hallucination/trap_refusal_rate",
    "citations/precision",
    "citations/recall",
    "latency/mean_s",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = (
        sorted((ROOT / "reports/stage4_step1").glob("model_*.json"))
        + sorted((ROOT / "reports/stage4_step2").glob("embedding_*.json"))
        + sorted((ROOT / "reports/stage4_step3").glob("anti_*.json"))
    )
    assert len(files) == 7, f"Ожидалось 7 JSON, найдено {len(files)}"

    entries = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["results"]
        orig_sr = [SampleResult(**{k: v for k, v in r.items() if k in ALLOWED_KEYS}) for r in rows]
        orig_agg = EvalReport(results=orig_sr).aggregate()
        json_summary = data.get("summary", {})
        for k in KEYS:
            if k in json_summary and k in orig_agg:
                assert abs(json_summary[k] - orig_agg[k]) < 1e-9, f"{path.name}: расхождение сводки по {k}"

        dataset_path = ROOT / "data/eval/sample_qa.jsonl"
        samples_by_id = {s.id: s for s in load_dataset(dataset_path)}
        assert all(r["sample_id"] in samples_by_id for r in rows), f"{path.name}: чужие sample_id"

        new_sr: list[SampleResult] = []
        changed: list[dict[str, Any]] = []
        for r, sr in zip(rows, orig_sr, strict=True):
            if not sr.refused:
                # Контроль точности восстановления: на исходно не-отказавших строках cited_docs обязан совпасть.
                recovered_check = recover_cited_docs(r["answer"], r["retrieved_chunks"])
                assert recovered_check == sr.cited_docs, (
                    f"{path.name}:{sr.sample_id}: восстановление ссылок не совпало с исходным {recovered_check} != {sr.cited_docs}"
                )
            new_refused = is_refusal(r["answer"])
            relevant_docs = samples_by_id[sr.sample_id].relevant_docs
            data_sr = {f.name: getattr(sr, f.name) for f in fields(SampleResult)}
            data_sr["refused"] = new_refused
            data_sr["refusal_correct"] = new_refused if not sr.answerable else not new_refused
            if new_refused != sr.refused:
                # В исходном Answer ссылки зависели от флага refused (при отказе citations=[]), поэтому
                # для сменивших класс строк восстанавливаем ссылки из текста ответа заново.
                cited = [] if new_refused else recover_cited_docs(r["answer"], r["retrieved_chunks"])
                data_sr["cited_docs"] = cited
                data_sr["citation_precision"] = m.citation_precision(cited, relevant_docs)
                data_sr["citation_recall"] = m.citation_recall(cited, relevant_docs)
            new_sr.append(SampleResult(**data_sr))
            if new_refused != sr.refused:
                changed.append(
                    {
                        "sample_id": sr.sample_id,
                        "answerable": sr.answerable,
                        "old_refused": sr.refused,
                        "new_refused": new_refused,
                        "is_exact_marker": r["answer"].strip() == NO_ANSWER_MARKER.strip(),
                        "cited_docs_recovered": data_sr["cited_docs"],
                        "citation_precision_recalc": data_sr["citation_precision"],
                        "citation_recall_recalc": data_sr["citation_recall"],
                        "answer_preview": truncate_markdown(r["answer"].replace("\n", " "), 180),
                    }
                )
        new_agg = EvalReport(results=new_sr).aggregate()
        cfg = data.get("config", {})
        rel = path.relative_to(ROOT).as_posix()
        entries.append(
            {
                "file": rel,
                "stage": rel.split("/")[1],
                "run_kind": (
                    "офлайн ExtractiveLLM (склейка фрагментов без LLM)"
                    if "/stage4_step2/" in rel
                    else "LLM через Ollama"
                ),
                "llm_model": cfg.get("llm", {}).get("model"),
                "prompt_profile": cfg.get("answer", {}).get("prompt_profile"),
                "verification": cfg.get("answer", {}).get("verification"),
                "judge_ran": any(r.get("judge") and r["judge"].get("parsed") for r in rows),
                "n": len(rows),
                "n_traps": sum(not r["answerable"] for r in rows),
                "summary_original_json": json_summary,
                "summary_aggregate_rebuilt": orig_agg,
                "summary_recalculated_is_refusal_v2": new_agg,
                "changed_rows": changed,
            }
        )

    payload = {
        "title": "Офлайн-пересчёт детектора отказов is_refusal v2 на прогонах этапов 4.1–4.3",
        "created_at": "2026-12-26",
        "method_note": (
            "Пересчитан флаг отказа refused (и refusal_correct) на уже сохранённых текстах ответов. "
            "token_f1, must_include, recall/mrr и latency_s не изменились. Для строк, сменивших класс отказа, "
            "cited_docs, citation_precision и citation_recall восстановлены из [n] в тексте по упорядоченным "
            "retrieved_chunks (у исходно отказавших строк в JSON стояли пустые cited_docs и нулевые citation_*). "
            "Точность восстановления проверена самотестом: на всех исходно не-отказавших строках 7 файлов "
            "восстановленные cited_docs совпали с сохранёнными без единого расхождения. Сводные citations/* — "
            "среднее только по неотказавшимся отвечаемым вопросам."
        ),
        "runs": entries,
    }
    (OUT_DIR / "recalculated_historical.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def f3(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}"

    lines = [
        "# Офлайн-пересчёт отказов на прогонах этапов 4.1–4.3 (без повторной генерации)",
        "",
        "Дата пересчёта: 26.12.2026. Скрипт: `scripts/recalculate_stage4_historical.py` (не требует Ollama и GPU).",
        "",
        "## Зачем это нужно",
        "",
        "До версии 1.1.4 функция `is_refusal` засчитывала отказ только в очень узких случаях: отказы длиннее "
        "заданного порога, содержащие ссылки `[1]` или сформулированные иначе (например, «Производитель не указал "
        "в документации…»), часто ошибочно считались обычными ответами. Наоборот, ответ, в котором модель сначала "
        "отвечала по существу, а потом добавляла оговорку про документацию, мог признаваться ложным отказом.",
        "",
        "Пересчёт выполнен **строго на сохранённых итоговых текстах ответов** семи JSON-отчётов. Сами JSON исходных "
        "прогонов не перезаписывались. Ни `token_f1`, ни `must_include` не изменились (тексты ответов те же).",
        "",
        "## Сводная таблица «было → после пересчёта»",
        "",
        "| Прогон | Модель / режим | Профиль, верификация | must_include | false_refusal (↓) | trap_refusal (↑) | цит. P | t, с | Судья | Изменённые строки |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        name = Path(e["file"]).stem
        s0, s1 = e["summary_original_json"], e["summary_recalculated_is_refusal_v2"]
        ver = "да" if e["verification"] else "нет"
        mode = "ExtractiveLLM (офлайн)" if "/stage4_step2/" in e["file"] else f"`{e['llm_model']}`"
        changed = ", ".join(f"{c['sample_id']} ({'отк.→отв.' if c['new_refused'] is False else 'отв.→отк.'})" for c in e["changed_rows"]) or "—"
        trap0 = s0.get("hallucination/trap_refusal_rate")
        trap1 = s1.get("hallucination/trap_refusal_rate")
        lines.append(
            f"| `{name}` | {mode} | {e['prompt_profile']}, вериф. {ver} | "
            f"{f3(s0['answer/must_include'])} | {f3(s0['hallucination/false_refusal_rate'])} → **{f3(s1['hallucination/false_refusal_rate'])}** | "
            f"{f3(trap0)} → **{f3(trap1)}** | {f3(s0.get('citations/precision'))} → **{f3(s1.get('citations/precision'))}** | "
            f"{s0['latency/mean_s']:.1f} | {'да' if e['judge_ran'] else 'не запускался'} | {changed} |"
        )
    lines += [
        "",
        "Примечание: в колонке «Изменённые строки» `отк.→отв.` означает, что старый код считал строку отказом, "
        "а пересчёт признал её полноценным ответом (устранён ложный отказ); `отв.→отк.` — наоборот, раньше отказ "
        "был пропущен. В строках `stage4_step2` ответы генерировал не LLM, а офлайн-класс `ExtractiveLLM`, который "
        "просто склеивает текст найденных фрагментов: поэтому его `trap_refusal = 0.0` — ожидаемое свойство склейки, "
        "а задержка 2.0–3.1 с — время поиска и склейки, а не инференса языковой модели.",
        "",
        "Как считаются ссылки в пересчёте: в `score_sample` при `refused=True` список `citations` пуст, поэтому у строк, "
        "которые старый детектор ошибочно отнёс к отказам, в JSON сохранены `cited_docs=[]` и `citation_precision=0.0`. "
        "Чтобы пересчёт не занижал ссылки таких строк, для них `cited_docs` и `citation_precision`/`recall` восстановлены "
        "заново: каждая ссылка `[n]` в тексте ответа отображается в документ чанка `retrieved_chunks[n-1]`. На всех "
        "исходно не-отказавших строках всех 7 файлов это восстановление совпало с сохранённым `cited_docs` (0 расхождений). "
        "Итог по ссылкам после пересчёта: `cit P = 1.000` во всех прогонах 4.1–4.3, `cit R` = 0.955 у `ExtractiveLLM` и "
        "`anti_baseline` и 1.000 у `model_qwen3_5_0_8b`, `anti_strict` и `anti_strict_verified`.",
        "",
        "## Почему это меняет выводы этапа 4.3",
        "",
        "В исходной сводке казалось, что `strict` без верификатора (`anti_strict`) ухудшает и ложные отказы "
        "(0.273), и ловушки (0.000), поэтому верификатор выглядел обязательным условием честности. После пересчёта "
        "на тех же самых текстах видно другое:",
        "",
    ]
    anti_strict = next(e for e in entries if e["file"].endswith("anti_strict.json"))
    anti_ver = next(e for e in entries if e["file"].endswith("anti_strict_verified.json"))
    lines += [
        f"- `anti_strict` (без верификатора): `false_refusal` = **{anti_strict['summary_recalculated_is_refusal_v2']['hallucination/false_refusal_rate']:.3f}**, "
        f"`trap_refusal` = **{anti_strict['summary_recalculated_is_refusal_v2']['hallucination/trap_refusal_rate']:.3f}**, "
        f"`must_include` = **{anti_strict['summary_recalculated_is_refusal_v2']['answer/must_include']:.3f}**.",
        f"- `anti_strict_verified` (с верификатором): `false_refusal` = **{anti_ver['summary_recalculated_is_refusal_v2']['hallucination/false_refusal_rate']:.3f}**, "
        f"`trap_refusal` = **{anti_ver['summary_recalculated_is_refusal_v2']['hallucination/trap_refusal_rate']:.3f}**, "
        f"`must_include` = **{anti_ver['summary_recalculated_is_refusal_v2']['answer/must_include']:.3f}**, "
        f"`token_f1` = **{anti_ver['summary_recalculated_is_refusal_v2']['answer/token_f1']:.3f}** (против {anti_strict['summary_recalculated_is_refusal_v2']['answer/token_f1']:.3f} без верификатора).",
        "",
        "То есть на этом маленьком учебном наборе (всего 13 вопросов, из них только 2 ловушки!) вывод о пользе "
        "верификатора по показателям отказов **не подтверждается пересчётом**: видимая проблема `strict` была во многом "
        "артефактом старого детектора `is_refusal`, а верификатор на этих текстах снижает полноту (`must_include` "
        "0.909 → 0.773) и повышает задержку (78.1 → 92.4 с). Окончательный вывод можно делать только после новых "
        "повторных прогонов на большом наборе с 16 ловушками и независимым судьёй.",
        "",
        "## Какие строки изменили классификацию",
        "",
    ]
    for e in entries:
        if not e["changed_rows"]:
            continue
        lines.append(f"### `{e['file']}`")
        lines.append("")
        for c in e["changed_rows"]:
            kind = "ложный отказ исправлен → ответ" if not c["new_refused"] else "отказ пропущен ранее → отказ"
            lines.append(f"- **{c['sample_id']}** ({kind}): {c['answer_preview']}")
        lines.append("")

    lines += [
        "## Отдельно о прогоне с судьёй от 22.10.2026 (`reports/test_baseline/qwen0.8b.md`)",
        "",
        "В Markdown-отчёте `reports/test_baseline/qwen0.8b.md` сохранены метрики судьи (`judge/faithfulness = 0.822`, "
        "`judge/completeness = 0.896`, `judge/hallucination_rate = 0.178`) и исторические `must_include = 1.000`, "
        "`token_f1 = 0.636`, `false_refusal = 0.000`, `trap_refusal = 0.000`, `latency = 93.5 с`. В этом прогоне судья "
        "использовался (та же модель `qwen3.5:0.8b` — самосуд). Полные тексты ответов там не сохранены (в `.md` каждый "
        "ответ обрезан примерно до 90 символов), а JSON с полными ответами этого прогона в репозитории нет, поэтому "
        "пересчитать `is_refusal` на этом файле нельзя — его числа отказов приведены только как исторический замер.",
        "",
        "Машинный результат пересчёта: `recalculated_historical.json`.",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Записаны {OUT_DIR / 'recalculated_historical.json'} и README.md")


if __name__ == "__main__":
    main()
