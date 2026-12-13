"""Собрать русскоязычный бенчмарк LinuxCNC из проверенного исходного набора."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/eval/linuxcnc_getting_running_qa.jsonl"
TARGET = ROOT / "data/eval/linuxcnc_ru_110.jsonl"
DOC = "LinuxCNC_Getting_and_Running_10_pages.md"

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


def item(i, question, answer, facts, tags, answerable=True):
    return {
        "id": f"lc{i:02d}",
        "question": question,
        "reference_answer": answer,
        "relevant_docs": [DOC] if answerable else [],
        "must_include": facts,
        "answerable": answerable,
        "tags": tags,
    }


NEW = [
    item(43, "Какая контрольная сумма MD5 указана для образа amd64?", "MD5 образа amd64: 1815aceaac0e7861747aa34d61846e79.", ["1815aceaac0e7861747aa34d61846e79"], ["checksum", "amd64"]),
    item(44, "Какая контрольная сумма SHA-256 указана для образа arm64?", "SHA-256 образа arm64: ff3ba9b8dfb93baf1e2232746655f8521a606bc0fab91bffc04ba74cc3be6bf0.", ["ff3ba9b8dfb93baf1e2232746655f8521a606bc0fab91bffc04ba74cc3be6bf0"], ["checksum", "arm64"]),
    item(45, "Какую команду zsync нужно выполнить для загрузки образа amd64?", "zsync https://www.linuxcnc.org/iso/linuxcnc_2.9.4-amd64.hybrid.iso", ["zsync https://www.linuxcnc.org/iso/linuxcnc_2.9.4-amd64.hybrid.iso"], ["zsync", "command"]),
    item(46, "Как работает zsync в Windows и где взять эту версию?", "В Windows zsync работает как консольное приложение; ссылка на порт находится на assembla.com.", ["console application", "assembla.com"], ["zsync", "Windows"]),
    item(47, "Встроена ли программа md5sum в Windows и Mac OS X?", "Нет, в Windows и Mac OS X программа md5sum не входит в стандартную поставку; предлагаются альтернативы.", ["do not come", "md5sum"], ["checksum", "Windows", "macOS"]),
    item(48, "Можно ли в Live-сеансе менять большинство системных настроек?", "Нет, в Live-сеансе нельзя изменять большинство системных настроек.", ["cannot", "system settings"], ["Live", "limitations"]),
    item(49, "По какому слову найти примерные конфигурации с экранными 3D-моделями станков?", "Такие конфигурации содержат слово Vismach.", ["Vismach"], ["Live", "simulation"]),
    item(50, "Что изменить в BIOS, если компьютер не загружается с DVD или USB?", "Возможно, потребуется изменить порядок загрузки в BIOS.", ["boot order", "BIOS"], ["Live", "BIOS"]),
    item(51, "С какими ядрами доступен Live Image на момент написания документа?", "Live Image доступен только с ядром preempt-rt и соответствующей версией LinuxCNC.", ["only", "preempt-rt"], ["Live", "kernel"]),
    item(52, "Как Update Manager помогает обновлять LinuxCNC после обычной установки?", "При подключении к сети Update Manager уведомляет об обновлениях LinuxCNC и позволяет установить их без знаний Linux.", ["Update Manager", "no Linux knowledge"], ["updates"]),
    item(53, "Что обычно происходит с существующей ОС при установке через Live/Install Image?", "Этот способ обычно заменяет существующую операционную систему.", ["replace", "existing operating system"], ["installation", "warning"]),
    item(54, "Для каких пользователей предназначены альтернативные методы установки?", "Для опытных пользователей, знакомых с администрированием Debian, образами, apt и вариантами ядер.", ["experienced users", "Debian system administration"], ["alternate installation"]),
    item(55, "Означает ли amd64, что система предназначена только для процессоров AMD?", "Нет, amd64 означает 64-разрядную систему и работает на любой 64-разрядной x86-системе.", ["64-bit", "any 64-bit x86"], ["architecture", "amd64"]),
    item(56, "Какие ядро и пакет указаны для Debian Bullseye amd64 с поддержкой симуляции?", "Для Debian Bullseye amd64 указаны preempt-rt и linuxcnc-uspace.", ["Bullseye", "preempt-rt", "linuxcnc-uspace"], ["Debian", "table"]),
    item(57, "На каких архитектурах указана установка Debian Buster с preempt-rt?", "Debian Buster с preempt-rt указан для amd64 и arm64.", ["Buster", "amd64", "arm64", "preempt-rt"], ["Debian", "table"]),
    item(58, "Для чего предназначена строка Any/Any/Stock/linuxcnc-uspace в таблице?", "Только для симуляции.", ["simulation ONLY"], ["kernel", "simulation"]),
    item(59, "Какая строка apt-репозитория указана для RTAI в Debian Bookworm?", "deb http://linuxcnc.org bookworm base", ["deb http://linuxcnc.org bookworm base"], ["RTAI", "repository"]),
    item(60, "Для каких разрядностей ОС доступны LinuxCNC и ядро RTAI?", "Они доступны только для 64-разрядных ОС.", ["only", "64-bit"], ["RTAI", "architecture"]),
    item(61, "Какому номеру версии Debian соответствует Bookworm в инструкции?", "Debian Bookworm — это Debian 12.", ["Debian 12"], ["Debian", "Bookworm"]),
    item(62, "Как выбрать другое окружение рабочего стола вместо Gnome при установке Debian?", "Выбрать Advanced Options → Alternative desktop environments, затем нужное окружение и Install или Graphical Install.", ["Advanced Options", "Alternative desktop environments"], ["Debian", "installation"]),
    item(63, "Какими двумя командами обновить пакеты Debian перед настройкой LinuxCNC?", "sudo apt-get update и sudo apt-get dist-upgrade.", ["sudo apt-get update", "sudo apt-get dist-upgrade"], ["Debian", "command"]),
    item(64, "Почему не рекомендуется устанавливать версию LinuxCNC непосредственно из Debian?", "Она является старой предварительной версией.", ["old pre-release", "not recommended"], ["Debian", "warning"]),
    item(65, "Какое точное ядро RT предлагается выбрать после перезагрузки Debian Bookworm?", "6.1.0-10-rt-amd64; номер может отличаться, важен суффикс -rt.", ["6.1.0-10-rt-amd64", "-rt"], ["Preempt-RT", "kernel"]),
    item(66, "Где в Grub может быть скрыт выбор ядра RT?", "В подменю Advanced options for Debian Bookworm.", ["Advanced options for Debian Bookworm", "Grub"], ["Preempt-RT", "Grub"]),
    item(67, "Как принудительно загружаться с RT-ядра через Synaptic?", "Найти linux-image, отметить исходное не-RT ядро Mark for Complete Removal и перезагрузиться.", ["linux-image", "Mark for Complete Removal"], ["Preempt-RT", "Synaptic"]),
    item(68, "Можно ли сохранить обычное и RT-ядра одновременно?", "Да, но потребуется настройка загрузки Grub, которая выходит за рамки документа.", ["retain both kernels", "Grub"], ["Preempt-RT", "Grub"]),
    item(69, "Как сделать загруженный linuxcnc-install.sh исполняемым?", "Выполнить chmod +x linuxcnc-install.sh.", ["chmod +x linuxcnc-install.sh"], ["Debian", "command"]),
    item(70, "Как запустить linuxcnc-install.sh после назначения права исполнения?", "Выполнить sudo ./linuxcnc-install.sh.", ["sudo ./linuxcnc-install.sh"], ["Debian", "command"]),
    item(71, "На какие две основы можно установить экспериментальную версию RTAI?", "На установку с Live DVD или на чистую 64-разрядную установку Debian Bookworm.", ["Live DVD", "Debian Bookworm 64-bit"], ["RTAI", "installation"]),
    item(72, "Что делает установочный скрипт, если обнаруживает ядро RTAI?", "Он останавливается до установки каких-либо пакетов.", ["RTAI kernel is detected", "stop"], ["RTAI", "installer"]),
    item(73, "Какую команду выполнить для обновления списка пакетов linuxcnc.org при установке RTAI?", "sudo apt-get update.", ["sudo apt-get update"], ["RTAI", "command"]),
    item(74, "Какую команду выполнить для удаления документации uspace перед установкой RTAI?", "sudo apt-get purge linuxcnc-doc*.", ["sudo apt-get purge linuxcnc-doc*"], ["RTAI", "command"]),
    item(75, "Где находятся скрипты для самостоятельного создания образа Raspberry Pi с LinuxCNC?", "В репозитории github.com/rodw-au/rpi-img-builder-lcnc.", ["rodw-au/rpi-img-builder-lcnc"], ["Raspberry Pi", "image"]),
    item(76, "Когда при запуске LinuxCNC открывается Configuration Selector?", "При запуске из меню CNC или из командной строки без указания INI-файла.", ["without specifying an INI", "Configuration Selector"], ["Configuration Selector"]),
    item(77, "Какие две основные группы конфигураций предлагает Configuration Selector?", "My Configurations и Sample Configurations.", ["My Configurations", "Sample Configurations"], ["Configuration Selector"]),
    item(78, "Что обозначает категория sim в Configuration Selector?", "Конфигурации с симулированным оборудованием для тестирования и обучения.", ["simulated hardware", "testing or learning"], ["sim", "configuration"]),
    item(79, "По какому признаку организованы конфигурации by_interface?", "По интерфейсу GUI.", ["by_interface", "GUI"], ["configuration"]),
    item(80, "По какому признаку организованы конфигурации by_machine?", "По станку или машине.", ["by_machine", "machine"], ["configuration"]),
    item(81, "Нужно ли запускать LinuxCNC для элементов категории apps?", "Обычно нет: это приложения, которые не требуют запуска LinuxCNC, но полезны для тестирования.", ["apps", "do not require starting LinuxCNC"], ["apps"]),
    item(82, "Что находится в категории attic?", "Устаревшие или исторические конфигурации.", ["obsolete or historical"], ["configuration"]),
    item(83, "Вокруг чего организованы наиболее полезные для новичков конфигурации sim?", "Вокруг поддерживаемых графических интерфейсов (GUI).", ["sim", "supported GUIs"], ["sim", "GUI"]),
    item(84, "Поддерживается ли интерфейс craftsman?", "Документация помечает craftsman как более не поддерживаемый.", ["craftsman", "no longer maintained"], ["sim", "GUI"]),
    item(85, "Для какого типа управления предназначен gmoccapy?", "Для сенсорного экрана.", ["gmoccapy", "touch screen"], ["sim", "GUI"]),
    item(86, "Что демонстрирует pyvcp_demo?", "Python Virtual Control Panel.", ["pyvcp_demo", "Python Virtual Control Panel"], ["sim", "GUI"]),
    item(87, "Чем qtdragon_hd отличается от qtdragon?", "qtdragon_hd — версия интерфейса с высоким разрешением.", ["qtdragon_hd", "high definition"], ["sim", "GUI"]),
    item(88, "Поддерживается ли tklinuxcnc?", "Нет, tklinuxcnc помечен как более не поддерживаемый.", ["tklinuxcnc", "no longer maintained"], ["sim", "GUI"]),
    item(89, "Какие четыре интерфейса входят в список by_interface?", "Например: mesa, parport, pico и pluto.", ["mesa", "parport", "pico", "pluto"], ["by_interface"]),
    item(90, "Есть ли tormach среди примеров by_machine?", "Да, tormach входит в список полных известных систем by_machine.", ["tormach", "by_machine"], ["by_machine"]),
    item(91, "Может ли конфигурация by_interface потребовать оборудование?", "Да, для использования такой конфигурации как отправной точки может потребоваться соответствующее оборудование.", ["Related hardware", "required"], ["by_interface", "hardware"]),
    item(92, "Может ли конфигурация by_machine потребовать полную систему?", "Да, для использования такой конфигурации может потребоваться полная система.", ["complete system", "required"], ["by_machine", "hardware"]),
    item(93, "Для чего предназначено приложение info?", "Оно создаёт файл с системной информацией, полезной для диагностики проблем.", ["info", "system information", "diagnosis"], ["apps"]),
    item(94, "Что содержит приложение gladevcp?", "Примеры приложений GladeVCP.", ["gladevcp", "example GladeVCP"], ["apps"]),
    item(95, "Какие четыре инструмента latency перечислены в документации?", "latency-histogram-1, latency-histogram, latency-test и latency-plot.", ["latency-histogram-1", "latency-histogram", "latency-test", "latency-plot"], ["apps", "latency"]),
    item(96, "Для чего предназначена категория parport в apps?", "Для приложений тестирования parport.", ["parport", "test"], ["apps"]),
    item(97, "Что тестируют приложения xhc-hb04?", "Беспроводной USB MPG xhc-hb04.", ["xhc-hb04", "USB wireless MPG"], ["apps"]),
    item(98, "Все ли приложения Apps предлагаются для копирования пользователю?", "Нет, только те, которые пользователь может полезно изменить.", ["only", "usefully modified"], ["apps"]),
    item(99, "Как запустить выбранную конфигурацию в Configuration Selector?", "Дважды щёлкнуть по конфигурации или нажать OK.", ["Double-click", "OK"], ["Configuration Selector"]),
    item(100, "Как создать значок конфигурации на рабочем столе Ubuntu?", "Выбрать Create Desktop Shortcut и нажать OK.", ["Create Desktop Shortcut", "OK"], ["Configuration Selector", "Ubuntu"]),
    item(101, "Какой максимальный ход оси X указан для LinuxCNC?", "В рассматриваемых разделах нет максимального хода оси X.", [], ["trap", "specification"], False),
    item(102, "Какой IP-адрес по умолчанию у Configuration Selector?", "В документации нет IP-адреса Configuration Selector.", [], ["trap", "network"], False),
    item(103, "Какой размер оперативной памяти обязателен для всех конфигураций sim?", "Точное обязательное количество ОЗУ не указано.", [], ["trap", "hardware"], False),
    item(104, "Какой лицензионный ключ нужен для активации LinuxCNC?", "В документации нет сведений о лицензионном ключе активации.", [], ["trap", "license"], False),
    item(105, "Какой пароль root рекомендует установщик Debian Bookworm?", "Документация не задаёт пароль root; напротив, его нельзя вводить.", [], ["trap", "password"], False),
    item(106, "Какая скорость записи DVD указана в МБ/с?", "Точная скорость в МБ/с не указана; рекомендована минимально возможная.", [], ["trap", "DVD"], False),
    item(107, "Какой номер телефона технической поддержки LinuxCNC указан в руководстве?", "Номер телефона поддержки не указан.", [], ["trap", "support"], False),
    item(108, "Какой сервер Discord официально назначен для установки LinuxCNC?", "В рассматриваемых разделах нет официального сервера Discord.", [], ["trap", "support"], False),
    item(109, "Какая версия LinuxCNC предназначена для 32-разрядной Windows?", "Нативная 32-разрядная версия для Windows не указана.", [], ["trap", "Windows"], False),
    item(110, "Какой максимальный размер INI-файла разрешён Configuration Selector?", "Максимальный размер INI-файла не указан.", [], ["trap", "configuration"], False),
]


def main() -> None:
    original = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(original) == len(QUESTIONS_RU) == 42
    for sample, question in zip(original, QUESTIONS_RU, strict=True):
        sample["question"] = question
        sample["benchmark_language"] = "ru"
        sample["source_sections"] = sample["tags"][:1]
    samples = original + NEW
    for sample in samples[42:]:
        sample["benchmark_language"] = "ru"
        sample["source_sections"] = sample["tags"][:1]
    ids = [sample["id"] for sample in samples]
    assert len(samples) == 110 and len(set(ids)) == 110
    assert sum(not sample["answerable"] for sample in samples) == 16
    TARGET.write_text(
        "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples),
        encoding="utf-8",
    )
    print(f"Записано {len(samples)} вопросов: {TARGET}")


if __name__ == "__main__":
    main()
