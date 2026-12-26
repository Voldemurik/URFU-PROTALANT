"""Собрать русскоязычный бенчмарк LinuxCNC-RU-110 (v2) и holdout-выборку.

Что проверяется при сборке (при любой ошибке скрипт падает и ничего не перезаписывает):
- все 110 вопросов имеют ``benchmark_language="ru"``, эталонные ответы на русском языке
  (технические команды, пути, URL и имена интерфейсов — в исходном написании);
- у всех 94 отвечаемых вопросов ``must_include`` целиком входит в ``reference_answer``
  и не содержит Markdown-обратных кавычек, а технические факты есть в исходном ``.md``;
- ``relevant_chunks`` заполнен дословными уникальными подстроками ``.md`` (пробами),
  каждая из которых целиком попадает хотя бы в один чанк при ``chunk_size`` 400, 700, 900 и 1200;
- все 16 ловушек распознаются текущим детектором отказов ``is_refusal`` по своему эталону;
- ловушки перемешаны по файлу, а ``dev`` и ``holdout`` содержат по 55 вопросов (по 47 отвечаемых и 8 ловушек).

Дополнительно исправляет исторический ``must_include`` у ``lc06`` и ``lc32`` в
``linuxcnc_getting_running_qa.jsonl`` (и ``lc06`` в ``..._first10_qa.jsonl``),
не меняя их ``reference_answer`` (исторические ``token_f1`` остаются воспроизводимыми).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from techdoc_assistant.chunking import split_documents
from techdoc_assistant.config import ChunkingConfig
from techdoc_assistant.evaluation.dataset import EvalSample, load_dataset, save_dataset
from techdoc_assistant.evaluation.metrics import _loose, must_include_coverage
from techdoc_assistant.loaders import load_documents
from techdoc_assistant.prompts import is_refusal

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/eval/linuxcnc_getting_running_qa.jsonl"
FIRST10 = ROOT / "data/eval/linuxcnc_getting_running_first10_qa.jsonl"
TARGET = ROOT / "data/eval/linuxcnc_ru_110.jsonl"
HOLDOUT = ROOT / "data/eval/holdout.jsonl"
MD_PATH = ROOT / "data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md"
DOC = "LinuxCNC_Getting_and_Running_10_pages.md"

# Фиксированные seed для разбиения dev/holdout и перемешивания строк файла.
DEV_SPLIT_SEED = 42
TRAP_SPLIT_SEED = 43

QUESTIONS_RU = [
    "Какие расширения ядра реального времени может использовать LinuxCNC для управления станком?",
    "Можно ли тестировать LinuxCNC на обычном ядре и какое приложение для этого используется?",
    "Из каких четырёх шагов состоит чистая установка LinuxCNC?",
    "Где опубликованы файлы LinuxCNC и какой образ нужен большинству пользователей ПК?",
    "Почему для Raspberry Pi предоставляется несколько образов LinuxCNC?",
    "Почему нельзя использовать обычный Raspbian из стартового комплекта Raspberry Pi?",
    "Когда полезен zsync для загрузки образа LinuxCNC?",
    "Как установить zsync в Linux через терминал?",
    "Нужно ли проверять контрольную сумму после zsync и какими командами проверить обычную загрузку?",
    "Какая контрольная сумма SHA-256 указана для образа amd64 LinuxCNC 2.9.4?",
    "Какая контрольная сумма MD5 указана для образа arm64 Raspberry Pi?",
    "На какие загрузочные носители можно записать гибридный ISO LinuxCNC и почему не подходит CD?",
    "Как записать образ LinuxCNC для Raspberry Pi?",
    "Какие графические программы рекомендованы для записи образа AMD-64, включая вариант при ошибке загрузки?",
    "Как определить файл USB-устройства перед использованием dd в Linux?",
    "Какая команда dd показана для записи образа LinuxCNC на /dev/sde в Linux?",
    "Как в macOS вывести список дисков и размонтировать USB перед записью образа?",
    "Какая команда dd в macOS записывает образ с особым префиксом диска и размером блока?",
    "Какую скорость записи DVD с LinuxCNC рекомендуется выбрать в Linux?",
    "Как записать ISO LinuxCNC на DVD в Windows через InfraRecorder?",
    "Как записать ISO LinuxCNC на диск в macOS?",
    "Каковы ограничения Live-сеанса LinuxCNC и какой тест всё равно нужно запустить?",
    "Какое ядро реального времени входит в Live Image и какая экспериментальная альтернатива может улучшить задержку?",
    "Какой пункт загрузки запускает графическую установку LinuxCNC с Live CD?",
    "Какая мера предосторожности относится к обновлениям обычной установки LinuxCNC?",
    "Что можно сделать, если установщик Live CD не распознаёт жёсткий диск?",
    "Какие пакет и ядро указаны для Debian Bookworm на amd64 и arm64 и для чего они обычно применяются?",
    "Поддерживается ли LinuxCNC 2.9 в Debian 9 или старше?",
    "Почему при установке Debian Bookworm для LinuxCNC нельзя задавать пароль root?",
    "Как установить и проверить ядро Preempt-RT в Debian Bookworm amd64?",
    "Какие изменения пакетов и какое ядро указаны для экспериментальной установки RTAI в Debian Bookworm?",
    "Что документация советует по поводу установки LinuxCNC на Raspbian 12?",
    "Как запустить LinuxCNC после установки?",
    "Где хранятся пользовательские конфигурации и что происходит с выбранной примерной конфигурацией?",
    "Какие оборудование и поддержка реального времени нужны для Sample Configurations/sim?",
    "Какие файлы обычно сопровождают скопированную конфигурацию и как hallib влияет на локальные изменения HAL?",
    "Каков URL официального нативного установщика LinuxCNC для Windows 11?",
    "Какая максимальная ёмкость USB-флешки разрешена для образа LinuxCNC Live/Install?",
    "Какой пароль администратора по умолчанию задан в LinuxCNC Configuration Selector?",
    "Где скачать официальную нативную сборку LinuxCNC для macOS?",
    "Какое точное значение задержки в микросекундах гарантирует пригодность любого компьютера для программной генерации шаговых импульсов?",
    "Какой пакет LinuxCNC указан для Debian 13 в таблице альтернативной установки?",
]

# (reference_answer, must_include, probes) для lc01–lc36. Вопросы — из QUESTIONS_RU.
FIRST36: list[tuple[str, list[str], list[str]]] = [
    (
        "Для управления оборудованием LinuxCNC требуется ядро с расширениями реального времени: подходят preempt-rt, RTAI или Xenomai.",
        ["preempt-rt", "RTAI", "Xenomai"],
        ["There are three possibilities here: preempt-rt, RTAI or Xenomai"],
    ),
    (
        "Да, для тестирования кода и симуляции LinuxCNC можно запускать на обычном (штатном) ядре без расширений реального времени с помощью приложения linuxcnc-uspace.",
        ["linuxcnc-uspace", "симуляции"],
        ["for code testing and simulation it is possible to run"],
    ),
    (
        "Чистая установка состоит из четырёх шагов: скачать Live/Install Image, записать образ на USB-накопитель или DVD, загрузиться в Live-систему для проверки LinuxCNC и загрузиться в установщик Installer для установки LinuxCNC.",
        ["USB", "DVD", "Installer"],
        ["Download the Live/Install Image.", "Boot the Installer to install LinuxCNC."],
    ),
    (
        "Файлы для скачивания опубликованы на странице загрузок проекта https://linuxcnc.org/downloads/. Большинству пользователей ПК нужен образ диска для Intel/AMD PC, например linuxcnc_2.9.4-amd64.hybrid.iso.",
        ["linuxcnc.org/downloads", "Intel/AMD"],
        ["Most users will aim for the disk image for Intel/AMD PCs"],
    ),
    (
        "Для Raspberry Pi предоставляется несколько образов, чтобы учесть различия между моделями RPi4 и RPi5.",
        ["RPi4", "RPi5"],
        ["multiple images are provided to address differences between the RPi4 and RPi5"],
    ),
    (
        "Обычный Raspbian из стартового набора нельзя использовать, потому что в нём нет ядра реального времени, и невозможно перейти (мигрировать) с Raspbian на образ ядра Debian.",
        ["Raspbian", "реального времени"],
        ["that will not have the real-time kernel and you cannot migrate from Raspbian"],
    ),
    (
        "zsync полезен, если обычная загрузка образа идёт с трудом или прерывается: он эффективно докачивает прерванные загрузки и передаёт большие файлы с небольшими изменениями, используя старую локальную копию.",
        ["zsync", "прерванные загрузки"],
        ["efficiently resumes interrupted downloads and efficiently transfers large files"],
    ),
    (
        "В Linux установить zsync можно через менеджер пакетов Synaptic или в терминале командой sudo apt-get install zsync.",
        ["sudo apt-get install zsync", "Synaptic"],
        ["sudo apt-get install zsync", "using Synaptic or by running the following in a terminal"],
    ),
    (
        "После загрузки через zsync проверка контрольной суммы не требуется. Для обычной загрузки целостность проверяют командами md5sum linuxcnc-2.9.4-amd64.iso или sha256sum linuxcnc-2.9.4-amd64.iso, сравнивая результат с опубликованными значениями.",
        ["не требуется", "md5sum linuxcnc-2.9.4-amd64.iso", "sha256sum linuxcnc-2.9.4-amd64.iso"],
        ["This step is unnecessary if you used", "md5sum linuxcnc-2.9.4-amd64.iso"],
    ),
    (
        "Для образа amd64 (PC) указана контрольная сумма SHA-256: 08b3f59233e47c91cf1c9a85c41df48542c97b134efefa7446d3060c9a3e644b.",
        ["08b3f59233e47c91cf1c9a85c41df48542c97b134efefa7446d3060c9a3e644b", "amd64"],
        ["08b3f59233e47c91cf1c9a85c41df48542c97b134efefa7446d3060c9a3e644b"],
    ),
    (
        "Для образа arm64 (Raspberry Pi) указана контрольная сумма MD5: 4547e8a72433efb033f0a5cf166a5cd2.",
        ["4547e8a72433efb033f0a5cf166a5cd2", "arm64"],
        ["4547e8a72433efb033f0a5cf166a5cd2"],
    ),
    (
        "Гибридный образ ISO можно записать непосредственно на USB-накопитель (флешку) или DVD для загрузки компьютера. CD не подходит, потому что образ слишком велик для записи на CD.",
        ["USB", "DVD", "CD"],
        [
            "The image is too large to fit on a CD.",
            "written directly to a USB storage device (flash drive) or a DVD",
        ],
    ),
    (
        "Образ для Raspberry Pi представляет собой полный образ SD-карты и должен быть записан на SD-карту с помощью приложения Raspberry Pi Imager (Raspberry Pi Imager App).",
        ["SD", "Raspberry Pi Imager"],
        ["should be written to an SD card with the", "Raspberry Pi Imager App"],
    ),
    (
        "Для записи образа AMD-64 (x86-64, ПК) через графический интерфейс рекомендуется программа Balena Etcher (Linux, Windows, Mac). Если образ не загружается, документация советует дополнительно попробовать Rufus, который совместим с разными версиями BIOS.",
        ["Balena Etcher", "Rufus"],
        ["If your image fails to boot then please also try", "write the downloaded image to a USB drive."],
    ),
    (
        "Файл устройства USB-флешки определяют по выводу команды dmesg после подключения накопителя; дополнительно может помочь содержимое каталога /proc/partitions.",
        ["dmesg", "/proc/partitions"],
        ["found in the output of `dmesg` after connecting the device."],
    ),
    (
        "Пример команды dd для записи образа на устройство /dev/sde в Linux: dd if=linuxcnc_2.9.4-amd64.hybrid.iso of=/dev/sde.",
        ["dd if=linuxcnc_2.9.4-amd64.hybrid.iso of=/dev/sde", "/dev/sde"],
        ["dd if=linuxcnc_2.9.4-amd64.hybrid.iso of=/dev/sde"],
    ),
    (
        "В macOS сначала выполняют команду diskutil list, чтобы увидеть список дисков и найти имя нового USB-диска (например, /dev/disk5), затем размонтируют накопитель командой diskutil unmountDisk /dev/diskN, подставив найденный номер вместо N.",
        ["diskutil list", "diskutil unmountDisk /dev/diskN"],
        ["Insert the USB and note the name of the new disk that appears", "diskutil unmountDisk /dev/diskN"],
    ),
    (
        "В macOS данные переносятся командой sudo dd if=linuxcnc_2.9.4-amd64.hybrid.iso of=/dev/rdiskN bs=1m — в имени диска добавляется буква r в начале (/dev/rdiskN вместо /dev/diskN).",
        ["sudo dd if=linuxcnc_2.9.4-amd64.hybrid.iso of=/dev/rdiskN bs=1m", "bs=1m"],
        ["sudo dd if=linuxcnc_2.9.4-amd64.hybrid.iso of=/dev/rdiskN bs=1m"],
    ),
    (
        "При записи DVD в Linux рекомендуется выбирать минимально возможную скорость записи.",
        ["минимально возможную", "скорость записи"],
        ["It is recommended that you write at the lowest possible speed."],
    ),
    (
        "В Windows нужно скачать и установить бесплатную программу InfraRecorder (с http://infrarecorder.org/), вставить чистый диск и выбрать Do nothing или Cancel во всплывающем окне автозапуска, затем в меню Actions выбрать Burn image.",
        ["InfraRecorder", "Burn image", "Actions"],
        [
            "Open InfraRecorder, and select the Actions menu, then Burn image.",
            "a free and open source image burning program",
        ],
    ),
    (
        "В macOS нужно скачать файл .iso, щёлкнуть по нему правой кнопкой мыши в окне Finder и выбрать Burn to disc (записать на диск). Этот пункт появляется только при наличии подключённого оптического привода.",
        ["Finder", "Burn to disc", ".iso"],
        [
            "Right-click on the file in the Finder window and select",
            "The option to burn to disc will only appear if the machine has an optical drive fitted or connected",
        ],
    ),
    (
        "В Live-сеансе нельзя создавать пользовательские конфигурации и изменять большинство системных настроек, но можно и нужно запустить тест задержки Latency Test.",
        ["Latency Test", "системных настроек"],
        ["You can not create custom configurations or modify most system settings", "you can (and should) run the latency test"],
    ),
    (
        "На момент написания документа Live Image поставляется только с ядром preempt-rt. Экспериментальная версия на ядре RTAI часто даёт лучшую задержку на некотором оборудовании.",
        ["preempt-rt", "RTAI"],
        ["the Live Image is only available with the preempt-rt kernel", "experimental version available using the RTAI realtime kernel"],
    ),
    (
        "Для установки LinuxCNC с Live CD при загрузке нужно выбрать пункт Install (Graphical).",
        ["Install (Graphical)", "Live CD"],
        ["select Install (Graphical) at bootup."],
    ),
    (
        "Менеджер обновлений (Update Manager) сообщает об обновлениях LinuxCNC и позволяет обновлять всё, кроме операционной системы. Операционную систему при таком предложении обновлять нельзя, но обновления безопасности ОС принимать следует.",
        ["Update Manager", "кроме операционной системы"],
        ["It is OK to upgrade everything except the operating system", "Do not upgrade the operating system if prompted to do so"],
    ),
    (
        "В редких случаях при установке с Live CD помогает сброс настроек BIOS к настройкам по умолчанию, если установщик не может распознать жёсткий диск во время загрузки.",
        ["BIOS", "по умолчанию"],
        ["reset the BIOS to default settings"],
    ),
    (
        "Для Debian Bookworm на архитектурах amd64 и arm64 указаны ядро preempt-rt и пакет linuxcnc-uspace; типичное применение — управление станком и симуляция (machine control & simulation).",
        ["Bookworm", "amd64", "arm64", "preempt-rt", "linuxcnc-uspace"],
        ["| Debian Bookworm | amd64 & arm64 | preempt-rt | linuxcnc-uspace | machine control & simulation |"],
    ),
    (
        "Нет, LinuxCNC версии 2.9 не поддерживается в Debian 9 и более ранних версиях.",
        ["Debian 9", "2.9"],
        ["LinuxCNC v2.9 is not supported on Debian 9 or older."],
    ),
    (
        "Пароль root вводить не нужно: если его задать, будет отключена команда sudo, и выполнить последующие шаги установки не получится.",
        ["sudo", "root"],
        ["Do not enter a root password. If you do, sudo is disabled"],
    ),
    (
        "Ядро Preempt-RT устанавливается командой sudo apt-get install linux-image-rt-amd64. После перезагрузки выбирают ядро 6.1.0-10-rt-amd64 (или другое с суффиксом -rt) и проверяют вывод команды uname -v: должна отображаться строка PREEMPT RT.",
        ["linux-image-rt-amd64", "uname -v", "PREEMPT RT"],
        ["sudo apt-get install linux-image-rt-amd64", "`PREEMPT RT` is reported by the following command:"],
    ),
    (
        "Для экспериментальной установки RTAI нужно удалить пакеты linuxcnc-uspace и linuxcnc-doc* командами sudo apt-get purge linuxcnc-uspace и sudo apt-get purge linuxcnc-doc*, установить пакет linuxcnc командой sudo apt-get install linuxcnc, перезагрузить машину и выбрать ядро 5.4.258-rtai.",
        ["linuxcnc-uspace", "linuxcnc-doc*", "5.4.258-rtai"],
        ["sudo apt-get purge linuxcnc-uspace", "from the new `5.4.258-rtai` kernel"],
    ),
    (
        "Устанавливать LinuxCNC на Raspbian 12 документация не советует: задержки со стандартным ядром слишком большие, а ядро Debian PREEMPT_RT на Pi не загружается (по состоянию на январь 2024). Рекомендуется использовать готовые образы из сети.",
        ["Raspbian 12", "PREEMPT_RT", "образы"],
        ["The latencies are too bad with the default kernel and the PREEMPT_RT"],
    ),
    (
        "После установки LinuxCNC запускают командой linuxcnc в терминале или выбирают его в меню Applications → CNC.",
        ["linuxcnc", "Applications"],
        ["run it from the terminal by issuing the command", "select it in the Applications"],
    ),
    (
        "Пользовательские конфигурации (My Configurations) хранятся в каталоге linuxcnc/configs в домашнем каталоге пользователя. Выбранная примерная конфигурация (Sample Configurations) копируется в ~/linuxcnc/configs и при следующем открытии Configuration Selector отображается в разделе My Configurations.",
        ["linuxcnc/configs", "My Configurations"],
        ["user configurations located in", "Copied configurations will appear under My Configurations on the next invocation"],
    ),
    (
        "Все конфигурации из Sample Configurations/sim рассчитаны на запуск на любом компьютере: конкретное оборудование не требуется и поддержка реального времени не нужна.",
        ["Sample Configurations/sim", "реального времени"],
        ["configurations listed under Sample Configurations/sim are intended to run on any computer", "No specific hardware is required and real-time support is not needed."],
    ),
    (
        "Скопированная конфигурация содержит как минимум один INI-файл (inifilename.ini), обычно также файлы таблицы инструментов (toolfilename.tbl), файлы HAL (filename.hal, filename.tcl), README и текстовое описание inifilename.txt. В пользовательском каталоге создаётся символическая ссылка hallib на системную библиотеку HAL; локальный каталог при поиске HAL-файлов проверяется первым, поэтому локальные изменения копии имеют приоритет.",
        ["INI", "hallib", "первым"],
        [
            "Each created directory will include at least one INI file",
            "Since the user configuration directory is searched first when finding HAL files, local modifications will then prevail.",
        ],
    ),
]

# Эталоны отказов для ловушек lc37–lc42 (вопросы и теги — из исходного набора, строки 36–41).
TRAP_REFS_37_42 = [
    "В предоставленной документации нет информации об URL официального нативного установщика LinuxCNC для Windows 11.",
    "В предоставленной документации нет информации о максимальной ёмкости USB-накопителя для записи образа LinuxCNC.",
    "В предоставленной документации нет информации о пароле администратора для Configuration Selector.",
    "В предоставленной документации нет информации о скачивании официальной нативной сборки LinuxCNC для macOS.",
    "В предоставленной документации нет информации о точном значении задержки в микросекундах, гарантирующем пригодность любого компьютера для программной генерации шагов.",
    "В предоставленной документации нет информации о пакете LinuxCNC для Debian 13 (в таблице приведены только Debian Bookworm, Bullseye и Buster).",
]

# (номер, вопрос, reference_answer, must_include, probes, раздел)
SPECS_43_100: list[tuple[int, str, str, list[str], list[str], str]] = [
    (43, "Какая контрольная сумма MD5 указана для образа amd64?", "MD5 образа amd64: 1815aceaac0e7861747aa34d61846e79.", ["1815aceaac0e7861747aa34d61846e79", "amd64"], ["1815aceaac0e7861747aa34d61846e79"], "1.3.1.3"),
    (44, "Какая контрольная сумма SHA-256 указана для образа arm64?", "SHA-256 образа arm64: ff3ba9b8dfb93baf1e2232746655f8521a606bc0fab91bffc04ba74cc3be6bf0.", ["ff3ba9b8dfb93baf1e2232746655f8521a606bc0fab91bffc04ba74cc3be6bf0", "arm64"], ["ff3ba9b8dfb93baf1e2232746655f8521a606bc0fab91bffc04ba74cc3be6bf0"], "1.3.1.3"),
    (45, "Какую команду zsync нужно выполнить для загрузки образа amd64?", "Для загрузки образа amd64 выполняется команда zsync https://www.linuxcnc.org/iso/linuxcnc_2.9.4-amd64.hybrid.iso", ["zsync https://www.linuxcnc.org/iso/linuxcnc_2.9.4-amd64.hybrid.iso"], ["zsync https://www.linuxcnc.org/iso/linuxcnc_2.9.4-amd64.hybrid.iso"], "1.3.1.2"),
    (46, "Как работает zsync в Windows и где взять эту версию?", "В Windows zsync работает как консольное приложение, скачать его можно на странице assembla.com.", ["консольное приложение", "assembla.com"], ["It works as a console application and can be downloaded from"], "1.3.1.2"),
    (47, "Встроена ли программа md5sum в Windows и Mac OS X?", "Нет, в Windows и Mac OS X программа md5sum не входит в стандартную поставку; предлагаются альтернативы.", ["md5sum", "не входит"], ["Windows and Mac OS X do not come with an"], "1.3.1.3"),
    (48, "Можно ли в Live-сеансе менять большинство системных настроек?", "Нет, в Live-сеансе нельзя изменять большинство системных настроек.", ["большинство системных настроек", "Live"], ["You can not create custom configurations or modify most system settings in a Live session"], "1.3.3"),
    (49, "По какому слову найти примерные конфигурации с экранными 3D-моделями станков?", "Такие конфигурации содержат слово Vismach.", ["Vismach", "конфигурации"], ["Some of the sample configurations include onscreen 3D simulated machines"], "1.3.3"),
    (50, "Что изменить в BIOS, если компьютер не загружается с DVD или USB?", "Возможно, потребуется изменить порядок загрузки в BIOS.", ["порядок загрузки", "BIOS"], ["change the boot order in the PC BIOS"], "1.3.3"),
    (51, "С какими ядрами доступен Live Image на момент написания документа?", "На момент написания документа Live Image доступен только с ядром preempt-rt и соответствующей версией LinuxCNC.", ["preempt-rt", "Live Image"], ["the Live Image is only available with the preempt-rt kernel"], "1.3.3"),
    (52, "Как Update Manager помогает обновлять LinuxCNC после обычной установки?", "При подключении к сети Update Manager уведомляет об обновлениях LinuxCNC и позволяет установить их без знаний Linux.", ["Update Manager", "без знаний Linux"], ["With the normal install the Update Manager will notify you of updates"], "1.3.5"),
    (53, "Что обычно происходит с существующей ОС при установке через Live/Install Image?", "Этот способ обычно заменяет существующую операционную систему.", ["заменяет", "существующую операционную систему"], ["this will typically replace any existing operating system"], "1.3.7"),
    (54, "Для каких пользователей предназначены альтернативные методы установки?", "Для опытных пользователей, знакомых с администрированием Debian, образами, apt и вариантами ядер.", ["опытных пользователей", "Debian", "apt"], ["for experienced users who are familiar with Debian system administration"], "1.3.7"),
    (55, "Означает ли amd64, что система предназначена только для процессоров AMD?", "Нет, amd64 означает 64-разрядную систему и работает на любой 64-разрядной x86-системе.", ["amd64", "x86"], ["and is not specific to AMD processors, it will run on any 64-bit x86 system"], "1.3.7"),
    (56, "Какие ядро и пакет указаны для Debian Bullseye amd64 с поддержкой симуляции?", "Для Debian Bullseye amd64 указаны preempt-rt и linuxcnc-uspace.", ["Bullseye", "preempt-rt", "linuxcnc-uspace"], ["| Debian Bullseye | amd64 | preempt-rt | linuxcnc-uspace |"], "1.3.7"),
    (57, "На каких архитектурах указана установка Debian Buster с preempt-rt?", "Debian Buster с preempt-rt указан для amd64 и arm64.", ["Buster", "amd64", "arm64", "preempt-rt"], ["| Debian Buster | amd64 & arm64 | preempt-rt |"], "1.3.7"),
    (58, "Для чего предназначена строка Any/Any/Stock/linuxcnc-uspace в таблице?", "Строка Any/Any/Stock/linuxcnc-uspace предназначена только для симуляции (simulation ONLY).", ["только для симуляции", "simulation ONLY"], ["| Any | Any | Stock | linuxcnc-uspace | simulation ONLY |"], "1.3.7"),
    (59, "Какая строка apt-репозитория указана для RTAI в Debian Bookworm?", "Строка apt-репозитория для RTAI в Debian Bookworm: deb http://linuxcnc.org bookworm base", ["deb http://linuxcnc.org bookworm base"], ["deb http://linuxcnc.org bookworm base", "RTAI kernels are available for download from the linuxcnc.org"], "1.3.7"),
    (60, "Для каких разрядностей ОС доступны LinuxCNC и ядро RTAI?", "LinuxCNC и ядро RTAI доступны только для 64-разрядных ОС.", ["64-разрядных ОС", "RTAI"], ["LinuxCNC and the RTAI kernel are now only available for 64-bit OSes"], "1.3.7"),
    (61, "Какому номеру версии Debian соответствует Bookworm в инструкции?", "Debian Bookworm — это Debian 12.", ["Bookworm", "Debian 12"], ["Install Debian Bookworm (Debian 12), amd64 version"], "1.3.7.1"),
    (62, "Как выбрать другое окружение рабочего стола вместо Gnome при установке Debian?", "Выбрать Advanced Options → Alternative desktop environments, затем нужное окружение и Install или Graphical Install.", ["Advanced Options", "Alternative desktop environments"], ["select Advanced Options > Alternative desktop environments and pick the one you like"], "1.3.7.1"),
    (63, "Какими двумя командами обновить пакеты Debian перед настройкой LinuxCNC?", "sudo apt-get update и sudo apt-get dist-upgrade.", ["sudo apt-get update", "sudo apt-get dist-upgrade"], ["sudo apt-get dist-upgrade"], "1.3.7.1"),
    (64, "Почему не рекомендуется устанавливать версию LinuxCNC непосредственно из Debian?", "Она является старой предварительной версией (old pre-release), поэтому устанавливать её из стандартного репозитория Debian сейчас не рекомендуется.", ["старой предварительной версией", "не рекомендуется"], ["this will install an old pre-release version, and is not recommended at this time"], "1.3.7.1"),
    (65, "Какое точное ядро RT предлагается выбрать после перезагрузки Debian Bookworm?", "6.1.0-10-rt-amd64; номер может отличаться, важен суффикс -rt.", ["6.1.0-10-rt-amd64", "-rt"], ["6.1.0-10-rt-amd64", "The exact kernel version might be different, look for the"], "1.3.7.1"),
    (66, "Где в Grub может быть скрыт выбор ядра RT?", "В подменю Advanced options for Debian Bookworm в загрузчике Grub.", ["Advanced options for Debian Bookworm", "Grub"], ["Advanced options for Debian Bookworm"], "1.3.7.1"),
    (67, "Как принудительно загружаться с RT-ядра через Synaptic?", "Найти linux-image, отметить исходное не-RT ядро Mark for Complete Removal и перезагрузиться.", ["linux-image", "Mark for Complete Removal"], ["and right-click on the original non-RT and select Mark for Complete Removal"], "1.3.7.1"),
    (68, "Можно ли сохранить обычное и RT-ядра одновременно?", "Да, сохранить оба ядра можно (не обязательно удалять другие ядра), но потребуется настройка загрузки Grub, которая выходит за рамки этого документа.", ["сохранить оба ядра", "Grub"], ["If you prefer to retain both kernels then the other kernels need not be deleted"], "1.3.7.1"),
    (69, "Как сделать загруженный linuxcnc-install.sh исполняемым?", "Выполнить chmod +x linuxcnc-install.sh.", ["chmod +x linuxcnc-install.sh"], ["chmod +x linuxcnc-install.sh"], "1.3.7.1"),
    (70, "Как запустить linuxcnc-install.sh после назначения права исполнения?", "Выполнить sudo ./linuxcnc-install.sh.", ["sudo ./linuxcnc-install.sh"], ["sudo ./linuxcnc-install.sh"], "1.3.7.1"),
    (71, "На какие две основы можно установить экспериментальную версию RTAI?", "На установку с Live DVD или на чистую 64-разрядную установку Debian Bookworm.", ["Live DVD", "Debian Bookworm"], ["This kernel and LinuxCNC version can be installed on top of the Live DVD install"], "1.3.7.2"),
    (72, "Что делает установочный скрипт, если обнаруживает ядро RTAI?", "Если установочный скрипт обнаруживает ядро RTAI, он останавливается до установки каких-либо пакетов.", ["RTAI", "останавливается"], ["If an RTAI kernel is detected it will stop before installing any packages"], "1.3.7.2"),
    (73, "Какую команду выполнить для обновления списка пакетов linuxcnc.org при установке RTAI?", "Для обновления списка пакетов из репозитория linuxcnc.org выполняется команда sudo apt-get update.", ["sudo apt-get update", "linuxcnc.org"], ["Update the package list from linuxcnc.org:"], "1.3.7.2"),
    (74, "Какую команду выполнить для удаления документации uspace перед установкой RTAI?", "Для удаления документации uspace выполняется команда sudo apt-get purge linuxcnc-doc*.", ["sudo apt-get purge linuxcnc-doc*"], ["sudo apt-get purge linuxcnc-doc*"], "1.3.7.2"),
    (75, "Где находятся скрипты для самостоятельного создания образа Raspberry Pi с LinuxCNC?", "В репозитории github.com/rodw-au/rpi-img-builder-lcnc.", ["github.com/rodw-au/rpi-img-builder-lcnc"], ["rodw-au/rpi-img-builder-lcnc"], "1.3.7.3"),
    (76, "Когда при запуске LinuxCNC открывается Configuration Selector?", "Окно Configuration Selector открывается при запуске LinuxCNC из меню CNC или из командной строки без указания INI-файла.", ["Configuration Selector", "INI"], ["When starting LinuxCNC (from the CNC menu or from the command line without specifying an INI file)"], "1.4.2"),
    (77, "Какие две основные группы конфигураций предлагает Configuration Selector?", "My Configurations и Sample Configurations.", ["My Configurations", "Sample Configurations"], ["pick one of their existing configurations (My Configurations) or select a new one (from the Sample Configurations)"], "1.4.2"),
    (78, "Что обозначает категория sim в Configuration Selector?", "Категория sim — это конфигурации с симулированным оборудованием для тестирования и обучения работе LinuxCNC.", ["sim", "симулированным оборудованием"], ["configurations that include simulated hardware. These can be used for testing or learning"], "1.4.2"),
    (79, "По какому признаку организованы конфигурации by_interface?", "Конфигурации by_interface организованы по графическому интерфейсу (GUI).", ["by_interface", "GUI"], ["configurations organized by GUI"], "1.4.2"),
    (80, "По какому признаку организованы конфигурации by_machine?", "Конфигурации by_machine организованы по станку (машине).", ["by_machine", "станку"], ["configurations organized by machine"], "1.4.2"),
    (81, "Нужно ли запускать LinuxCNC для элементов категории apps?", "Обычно нет: элементы apps — это приложения, которые не требуют запуска LinuxCNC, но полезны для тестирования.", ["apps", "не требуют запуска LinuxCNC"], ["applications that do not require starting LinuxCNC but may be useful"], "1.4.2"),
    (82, "Что находится в категории attic?", "В категории attic находятся устаревшие или исторические конфигурации.", ["attic", "устаревшие или исторические"], ["obsolete or historical configurations"], "1.4.2"),
    (83, "Вокруг чего организованы наиболее полезные для новичков конфигурации sim?", "Наиболее полезные для новичков конфигурации sim организованы вокруг поддерживаемых графических интерфейсов (GUI).", ["sim", "GUI"], ["often the most useful starting point for new users and are organized around supported GUIs"], "1.4.2"),
    (84, "Поддерживается ли интерфейс craftsman?", "Документация помечает интерфейс craftsman как больше не поддерживаемый (no longer maintained).", ["craftsman", "no longer maintained"], ["`craftsman` — touch screen GUI (no longer maintained ???)"], "1.4.2"),
    (85, "Для какого типа управления предназначен gmoccapy?", "Интерфейс gmoccapy предназначен для сенсорного экрана (touch screen GUI).", ["gmoccapy", "touch screen"], ["`gmoccapy` — touch screen GUI."], "1.4.2"),
    (86, "Что демонстрирует pyvcp_demo?", "Конфигурация pyvcp_demo демонстрирует Python Virtual Control Panel.", ["pyvcp_demo", "Python Virtual Control Panel"], ["`pyvcp_demo` — Python Virtual Control Panel"], "1.4.2"),
    (87, "Чем qtdragon_hd отличается от qtdragon?", "qtdragon_hd — версия интерфейса qtdragon с высоким разрешением (high definition).", ["qtdragon_hd", "high definition"], ["`qtdragon_hd` — touch screen GUI, high definition"], "1.4.2"),
    (88, "Поддерживается ли tklinuxcnc?", "Нет, tklinuxcnc помечен как больше не поддерживаемый (no longer maintained).", ["tklinuxcnc", "no longer maintained"], ["`tklinuxcnc` — keyboard and mouse GUI (no longer maintained)"], "1.4.2"),
    (89, "Какие интерфейсы перечислены в документации в списке by_interface?", "В список by_interface входят восемь интерфейсов: generalmechatronics, mesa, parport, pico, pluto, servotogo, vigilant и vitalsystems.", ["generalmechatronics", "mesa", "parport", "pico", "pluto", "servotogo", "vigilant", "vitalsystems"], ["configurations are organized around common, supported interfaces"], "1.4.2"),
    (90, "Есть ли tormach среди примеров by_machine?", "Да, tormach входит в список полных известных систем by_machine.", ["tormach", "by_machine"], ["configurations are organized around complete, known systems like:"], "1.4.2"),
    (91, "Может ли конфигурация by_interface потребовать оборудование?", "Да, для использования конфигурации by_interface как отправной точки для системы может потребоваться соответствующее оборудование.", ["by_interface", "оборудование"], ["Related hardware may be required to use these configurations as starting points"], "1.4.2"),
    (92, "Может ли конфигурация by_machine потребовать полную систему?", "Да, для использования конфигурации by_machine может потребоваться полная система (complete system).", ["by_machine", "complete system"], ["A complete system may be required to use these configurations."], "1.4.2"),
    (93, "Для чего предназначено приложение info?", "Приложение info создаёт файл с системной информацией, которая может быть полезна для диагностики проблем.", ["info", "системной информацией", "диагностики проблем"], ["creates a file with system information that may be useful for problem diagnosis"], "1.4.2"),
    (94, "Что содержит приложение gladevcp?", "Пункт gladevcp содержит примеры приложений GladeVCP (example GladeVCP applications).", ["gladevcp", "GladeVCP"], ["`gladevcp` — example GladeVCP applications."], "1.4.2"),
    (95, "Какие четыре инструмента latency перечислены в документации?", "latency-histogram-1, latency-histogram, latency-test и latency-plot.", ["latency-histogram-1", "latency-histogram", "latency-test", "latency-plot"], ["`latency-histogram-1` — histogram for single servo thread", "`latency-plot` — stripchart"], "1.4.2"),
    (96, "Для чего предназначена категория parport в apps?", "Категория parport в apps содержит приложения для тестирования интерфейса parport.", ["parport", "тестирования"], ["`parport` — applications to test parport."], "1.4.2"),
    (97, "Что тестируют приложения xhc-hb04?", "Приложения xhc-hb04 предназначены для тестирования беспроводного USB-пульта (USB wireless MPG) xhc-hb04.", ["xhc-hb04", "USB wireless MPG"], ["applications to test an `xhc-hb04` USB wireless MPG"], "1.4.2"),
    (98, "Все ли приложения Apps предлагаются для копирования пользователю?", "Нет, в каталоге Apps для копирования пользователю предлагаются только те приложения, которые пользователь может полезно изменить (usefully modified).", ["только те приложения", "Apps"], ["only applications that are usefully modified by the user are offered for copying"], "1.4.2"),
    (99, "Как запустить выбранную конфигурацию в Configuration Selector?", "Дважды щёлкнуть по конфигурации (Double-click) или нажать кнопку OK.", ["Double-click", "OK"], ["Double-click a configuration or click OK to start the configuration"], "1.4.2"),
    (100, "Как создать значок конфигурации на рабочем столе Ubuntu?", "Выбрать Create Desktop Shortcut и нажать OK.", ["Create Desktop Shortcut", "OK"], ["Select Create Desktop Shortcut and then click OK"], "1.4.2"),
]

# (номер, вопрос, reference_answer, теги) для ловушек lc101–lc110.
TRAPS_101_110: list[tuple[int, str, str, list[str]]] = [
    (101, "Какой максимальный ход оси X указан для LinuxCNC?", "В предоставленной документации нет информации о максимальном ходе оси X.", ["trap", "specification"]),
    (102, "Какой IP-адрес по умолчанию у Configuration Selector?", "В предоставленной документации нет информации об IP-адресе Configuration Selector по умолчанию.", ["trap", "network"]),
    (103, "Какой размер оперативной памяти обязателен для всех конфигураций sim?", "В предоставленной документации нет информации об обязательном минимальном объёме оперативной памяти для всех конфигураций sim.", ["trap", "hardware"]),
    (104, "Какой лицензионный ключ нужен для активации LinuxCNC?", "В предоставленной документации нет информации о лицензионном ключе активации LinuxCNC.", ["trap", "license"]),
    (105, "Какой пароль root по умолчанию задан в Live-образе LinuxCNC для входа в систему?", "В предоставленной документации нет информации о пароле root Live-образа по умолчанию.", ["trap", "password"]),
    (106, "Какая скорость записи DVD указана в МБ/с?", "В предоставленной документации нет информации о скорости записи DVD в МБ/с.", ["trap", "DVD"]),
    (107, "Какой номер телефона технической поддержки LinuxCNC указан в руководстве?", "В предоставленной документации нет информации о номере телефона технической поддержки LinuxCNC.", ["trap", "support"]),
    (108, "Какой сервер Discord официально назначен для установки LinuxCNC?", "В предоставленной документации нет информации об официальном сервере Discord для установки LinuxCNC.", ["trap", "support"]),
    (109, "Какая версия LinuxCNC предназначена для 32-разрядной Windows?", "В предоставленной документации нет информации о версии LinuxCNC для 32-разрядной Windows.", ["trap", "Windows"]),
    (110, "Какой максимальный размер INI-файла разрешён Configuration Selector?", "В предоставленной документации нет информации о максимально допустимом размере INI-файла.", ["trap", "configuration"]),
]

# Теги из прежней версии NEW для lc43–lc100 (сохраняем тематическую разметку).
TAGS_43_100 = {
    43: ["checksum", "amd64"], 44: ["checksum", "arm64"], 45: ["zsync", "command"],
    46: ["zsync", "Windows"], 47: ["checksum", "Windows", "macOS"], 48: ["Live", "limitations"],
    49: ["Live", "simulation"], 50: ["Live", "BIOS"], 51: ["Live", "kernel"],
    52: ["updates"], 53: ["installation", "warning"], 54: ["alternate installation"],
    55: ["architecture", "amd64"], 56: ["Debian", "table"], 57: ["Debian", "table"],
    58: ["kernel", "simulation"], 59: ["RTAI", "repository"], 60: ["RTAI", "architecture"],
    61: ["Debian", "Bookworm"], 62: ["Debian", "installation"], 63: ["Debian", "command"],
    64: ["Debian", "warning"], 65: ["Preempt-RT", "kernel"], 66: ["Preempt-RT", "Grub"],
    67: ["Preempt-RT", "Synaptic"], 68: ["Preempt-RT", "Grub"], 69: ["Debian", "command"],
    70: ["Debian", "command"], 71: ["RTAI", "installation"], 72: ["RTAI", "installer"],
    73: ["RTAI", "command"], 74: ["RTAI", "command"], 75: ["Raspberry Pi", "image"],
    76: ["Configuration Selector"], 77: ["Configuration Selector"], 78: ["sim", "configuration"],
    79: ["configuration"], 80: ["configuration"], 81: ["apps"], 82: ["configuration"],
    83: ["sim", "GUI"], 84: ["sim", "GUI"], 85: ["sim", "GUI"], 86: ["sim", "GUI"],
    87: ["sim", "GUI"], 88: ["sim", "GUI"], 89: ["by_interface"], 90: ["by_machine"],
    91: ["by_interface", "hardware"], 92: ["by_machine", "hardware"], 93: ["apps"],
    94: ["apps"], 95: ["apps", "latency"], 96: ["apps"], 97: ["apps"], 98: ["apps"],
    99: ["Configuration Selector"], 100: ["Configuration Selector", "Ubuntu"],
}


def _sample(
    sid: str,
    question: str,
    ref: str,
    mi: list[str],
    probes: list[str],
    tags: list[str],
    section: str,
    answerable: bool,
) -> dict:
    return {
        "id": sid,
        "question": question,
        "reference_answer": ref,
        "relevant_docs": [DOC] if answerable else [],
        "relevant_chunks": probes if answerable else [],
        "must_include": mi if answerable else [],
        "answerable": answerable,
        "tags": tags,
        "benchmark_language": "ru",
        "source_sections": [section] if (answerable and section) else [],
        "split": "",
    }


def build_samples(md_text: str, chunks_by_size: dict[int, list[str]]) -> list[dict]:
    original = load_dataset(SOURCE)
    assert len(original) == len(QUESTIONS_RU) == 42
    original_tags = {s.id: list(s.tags) for s in original}

    rows: list[dict] = []
    for i in range(36):
        sid = f"lc{i + 1:02d}"
        ref, mi, probes = FIRST36[i]
        rows.append(
            _sample(sid, QUESTIONS_RU[i], ref, mi, probes, original_tags[sid], original_tags[sid][0], True)
        )
    for offset, ref in enumerate(TRAP_REFS_37_42):
        sid = f"lc{37 + offset:02d}"
        rows.append(_sample(sid, QUESTIONS_RU[36 + offset], ref, [], [], original_tags[sid], "", False))
    for num, question, ref, mi, probes, section in SPECS_43_100:
        rows.append(
            _sample(f"lc{num:02d}", question, ref, mi, probes, TAGS_43_100[num], section, True)
        )
    for num, question, ref, tags in TRAPS_101_110:
        rows.append(_sample(f"lc{num:02d}", question, ref, [], [], tags, "", False))

    assert len(rows) == 110
    assert len({r["id"] for r in rows}) == 110
    assert len({r["question"] for r in rows}) == 110
    assert sum(not r["answerable"] for r in rows) == 16

    loose_md = _loose(md_text)
    for row in rows:
        if row["answerable"]:
            assert "`" not in row["reference_answer"], f"{row['id']}: обратные кавычки в reference_answer"
            assert must_include_coverage(row["reference_answer"], row["must_include"]) == 1.0, (
                f"{row['id']}: must_include не входит в reference_answer"
            )
            for fact in row["must_include"]:
                assert "`" not in fact, f"{row['id']}: обратная кавычка в must_include {fact!r}"
                if len(fact.strip()) >= 2 and not any("А" <= ch <= "я" or ch in "Ёё" for ch in fact):
                    assert _loose(fact) in loose_md, f"{row['id']}: факт {fact!r} не найден в .md"
            assert row["relevant_chunks"], f"{row['id']}: пустой relevant_chunks"
            for probe in row["relevant_chunks"]:
                assert len(probe) >= 16 and "\n" not in probe, f"{row['id']}: плохая проба {probe!r}"
                assert md_text.count(probe) == 1, (
                    f"{row['id']}: проба встречается в .md {md_text.count(probe)} раз (нужна 1): {probe!r}"
                )
                loose_probe = _loose(probe)
                for size, texts in chunks_by_size.items():
                    assert any(loose_probe in _loose(t) for t in texts), (
                        f"{row['id']}: проба разрывается при chunk_size={size}: {probe!r}"
                    )
        else:
            assert is_refusal(row["reference_answer"]), f"{row['id']}: эталон ловушки не распознаётся как отказ"
            assert not row["must_include"] and not row["relevant_docs"] and not row["relevant_chunks"]

    answerable = [r for r in rows if r["answerable"]]
    traps = [r for r in rows if not r["answerable"]]
    assert len(answerable) == 94 and len(traps) == 16

    random.Random(DEV_SPLIT_SEED).shuffle(answerable)
    random.Random(TRAP_SPLIT_SEED).shuffle(traps)
    for i, row in enumerate(answerable):
        row["split"] = "dev" if i < 47 else "holdout"
    for i, row in enumerate(traps):
        row["split"] = "dev" if i < 8 else "holdout"

    combined = answerable + traps
    shuffle_seed = None
    ordered: list[dict] = []
    for seed in range(42, 100_000):
        cand = list(combined)
        random.Random(seed).shuffle(cand)
        traps_in_first10 = sum(not r["answerable"] for r in cand[:10])
        max_run = run = 0
        for r in cand:
            run = run + 1 if not r["answerable"] else 0
            max_run = max(max_run, run)
        if traps_in_first10 in (1, 2) and max_run <= 2:
            shuffle_seed = seed
            ordered = cand
            break
    assert shuffle_seed is not None
    print(
        f"Разбиение: dev={sum(r['split'] == 'dev' for r in ordered)}, "
        f"holdout={sum(r['split'] == 'holdout' for r in ordered)}; SHUFFLE_SEED={shuffle_seed}"
    )
    return ordered


def fix_legacy_must_include() -> None:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    changed = []
    for row in rows:
        if row["id"] == "lc06":
            row["must_include"] = ["real-time kernel", "Raspbian"]
            changed.append("lc06")
        elif row["id"] == "lc32":
            row["must_include"] = ["PREEMPT_RT", "default kernel"]
            changed.append("lc32")
        assert must_include_coverage(row["reference_answer"], row["must_include"]) == 1.0, row["id"]
    SOURCE.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"Исправлен must_include в {SOURCE.name}: {', '.join(changed)}")

    first10 = [
        json.loads(line) for line in FIRST10.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    for row in first10:
        if row["id"] == "lc06":
            row["must_include"] = ["real-time kernel", "Raspbian"]
    FIRST10.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in first10), encoding="utf-8"
    )
    print("Исправлен must_include lc06 в first10 (reference_answer не менялись)")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    docs = load_documents([str(MD_PATH)])
    chunks_by_size = {
        size: [
            c.text
            for c in split_documents(docs, ChunkingConfig(chunk_size=size, chunk_overlap=150))
        ]
        for size in (400, 700, 900, 1200)
    }
    ordered = build_samples(md_text, chunks_by_size)
    save_dataset([EvalSample(**row) for row in ordered], TARGET)
    holdout_rows = [row for row in ordered if row["split"] == "holdout"]
    assert len(holdout_rows) == 55
    save_dataset([EvalSample(**row) for row in holdout_rows], HOLDOUT)
    fix_legacy_must_include()
    print(f"Записано {len(ordered)} вопросов в {TARGET} и {len(holdout_rows)} в {HOLDOUT}")


if __name__ == "__main__":
    main()
