# Карта лицензий репозитория

В репозитории одновременно находятся код, вымышленные учебные тексты, реальная документация LinuxCNC (и производные от неё файлы) и авторская разметка вопросов. У них **разные лицензии** — короткий перечень ниже помогает не перепутать условия использования.

| Что именно | Где лежит | Лицензия | Где читать текст и условия |
|---|---|---|---|
| Исходный код пакета и скрипты | `src/`, `scripts/`, `tests/`, `training/` (код) | **MIT** | [`LICENSE`](../LICENSE) |
| Вымышленные учебные документы о станках ФС-400, КЛ-12, ПЛК-200 | `data/sample_docs/` | **MIT** (оригинальные вымышленные тексты автора проекта) | [`LICENSE`](../LICENSE) |
| Вырезка PDF документации LinuxCNC 2.9 (25 страниц, 56–80 полного PDF) | `docs/LinuxCNC_Documentation_2.9.pdf` | **GFDL-1.1-or-later** | [`GFDL-1.1.txt`](./GFDL-1.1.txt), уведомления ниже |
| Производный Markdown разделов 1.3–1.4 (страницы 61–70 полного PDF) | `data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md` | **GFDL-1.1-or-later** (производный от LinuxCNC) | [`GFDL-1.1.txt`](./GFDL-1.1.txt) |
| Авторская разметка наборов вопросов: вопросы, теги, `must_include`, структура, деление `dev`/`holdout` | `data/eval/*.jsonl` | **CC BY 4.0** (с учётом раздела ниже про эталонные тексты) | [creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/) и `data/eval/BENCHMARK_LICENSE.md` |
| Эталонные ответы `reference_answer` и пробы `relevant_chunks` в части пересказа/цитат документации LinuxCNC | `data/eval/linuxcnc_*.jsonl`, `data/eval/holdout.jsonl` | **GFDL-1.1-or-later** как производные от текста LinuxCNC | [`GFDL-1.1.txt`](./GFDL-1.1.txt) |
| Документация проекта, отчёты и скриншоты собственного запуска | `docs/*.md`, `reports/` (кроме производных текстов LinuxCNC) | **MIT** (см. также [`LICENSE`](../LICENSE)); скриншоты являются иллюстрацией запуска кода и публичного PDF | — |

## Подробнее о GNU FDL 1.1+ (документация LinuxCNC)

Документация LinuxCNC 2.9 распространяется проектом LinuxCNC.org по **GNU Free Documentation License, версии 1.1 или любой более поздней** (SPDX-идентификатор `GFDL-1.1-or-later`), без Invariant Sections, Front-Cover Texts и Back-Cover Texts.

В полном официальном PDF `LinuxCNC_Documentation.pdf` (1347 страниц, версия `LinuxCNC V2.9.7-9-gd435482ad1, 22 Oct 2025`, источник https://linuxcnc.org/docs/2.9/pdf/LinuxCNC_Documentation.pdf, SHA-256 `996de93388aea13fe5aebd232d6641410255d83f2df6f74755431e8a3196f5f2` — см. `docs/corpus.md`) условия лицензирования указаны на двух страницах (нумерация страниц PDF-файла, не печатных номеров внизу страницы):

1. **Страница 1334 PDF** (глава 14 *Overleaf*):
   - уведомление: `Copyright©2000-2020LinuxCNC.org`;
   - разрешение: Permission is granted to copy, distribute and/or modify this document under the terms of the GNU Free Documentation License, Version 1.1 or any later version published by the Free Software Foundation; with no Invariant Sections, no Front-Cover Texts, and no Back-Cover Texts.
2. **Страница 1341 PDF** (глава 16 *Copyright*, раздел `16.1.1 Copyright Terms` — на печатной странице слово Terms разбито как `T erms`):
   - уведомление: `Copyright (c) 2000-2022 LinuxCNC.org`;
   - то же разрешение по GFDL версии 1.1 или новее без неизменяемых разделов и текстов обложек.
   - на этой же странице начинается раздел `16.1.2 GNU Free Documentation License` (`Version 1.1, March 2000`, `Copyright © 2000 Free Software Foundation, Inc.`) — verbatim-текст самой лицензии.

Официальный текст лицензии GNU FDL 1.1 без изменений лежит в файле [`GFDL-1.1.txt`](./GFDL-1.1.txt) (скачан с https://www.gnu.org/licenses/old-licenses/fdl-1.1.txt). Актуальный адрес документации лицензии: https://www.gnu.org/licenses/old-licenses/fdl-1.1.html.

### Какие изменения внесены в материалы LinuxCNC в этом репозитории (фиксация изменений по GFDL)

В соответствии с требованиями GFDL фиксируем внесённые изменения относительно полного оригинала `LinuxCNC_Documentation.pdf`:

1. `docs/LinuxCNC_Documentation_2.9.pdf` — **вырезка** из 25 страниц полного PDF (страницы **56–80** полного файла, начало главы 1: разделы **1.1–1.2**). Само содержимое страниц не редактировалось, изменён состав страниц файла.
2. `data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md` — **конвертация в Markdown** разделов **1.3–1.4** (страницы **61–70** полного PDF = страницы **6–15** 25-страничной вырезки). Удалены повторяющиеся колонтитулы/заголовки страниц и переносы строк, таблицы приведены к разметке Markdown (`| ... |`), добавлены Markdown-заголовки и ссылки. Исходный английский текст сохранён.
3. В наборах `data/eval/` эталонные ответы `reference_answer` для `LinuxCNC-RU-110` — **русский перевод и пересказ** соответствующих фрагментов английской документации (выполнены вручную автором проекта, дата правок — 26.12.2026), а `relevant_chunks` — **дословные английские цитаты-пробы** из `.md`. Переводы и пересказы считаются производными документами GFDL и распространяются на тех же условиях GFDL-1.1-or-later.

## Почему так (а не «всё под MIT»)

Перелицензировать чужую документацию под MIT нельзя: GNU FDL допускает распространение модифицированных версий только на условиях самой GNU FDL (с указанием изменений и сохранением текста лицензии). Поэтому код остаётся под MIT, авторские вопросы и теги — под CC BY 4.0, а тексты и переводы документации LinuxCNC — под GFDL-1.1-or-later. Используя или распространяя файлы проекта, соблюдайте лицензию той части, которую вы берёте.

Материалы LinuxCNC предоставляются «как есть», без гарантий, в объёме, допускаемом применимым правом и условиями GFDL.
