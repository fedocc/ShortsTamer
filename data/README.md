# Данные

Схема корпуса и правила оценки описаны в [документе о данных](../docs/DATASET.md).

В `raw/` хранятся исходные XML и метаданные. Каталоги `raw/`, `processed/` и `artifacts/` исключены из Git. В репозитории сохраняются описание происхождения данных, манифесты и проверенные сводки.

## Единый выпуск

Актуальная версия — `artifacts/shortstamer-corpus-v1-2026-11-24/manifest.json`. [Описание, сохранность и исправления](../docs/CORPUS_RELEASE.md). Общий поток документов читает `scripts/corpus_release.py`; главный ID — `target_id`, рабочий текст — `retrieval_text`, пригодность — `retrieval_eligible`. Исходные `document_id` не переименованы.

[Предварительный набор запросов](../docs/EVALUATION_DATASET.md) находится в `artifacts/shortstamer-evaluation-proxy-v1-2026-11-24/`: 80 для настройки, 80 для отложенной проверки и 40 технических цитат. Авторские тексты, решения и манифесты — в `data/evaluation/`; чужие цитаты и полные данные остаются вне Git. Ни эти примеры, ни старый smoke-набор не являются итоговым тестом реальных Shorts.

## Историческая основа субтитров v4

Исходная версия субтитров v4 находится локально в `artifacts/opensubtitles-ru-recovered-v4/`. Сохранены 5 086 источников, 3 918 197 непустых исходных предложений и 976 374 окна. Исходный `text` не менялся. Отдельный `dialogue_text` содержит 974 669 уникальных непустых текстов с обратимыми исключениями служебных строк и разметки.

[Текущее восстановление времени](../docs/TIME_RECOVERY.md). [Текст и служебные вставки](../docs/SUBTITLE_CLEANUP.md). [Выбор источников v2](../docs/CORPUS_REVISION.md).

При подготовке с нуля собираются основа v2, разметка v3 и перенос времени v4. Каждый снимок проверяется отдельно.

```bash
python3 scripts/prepare_imdb_metadata.py
python3 scripts/build_subtitle_corpus.py
python3 scripts/validate_subtitle_corpus.py artifacts/opensubtitles-ru-diverse-v2
python3 scripts/clean_subtitle_corpus.py
python3 scripts/validate_subtitle_corpus.py artifacts/opensubtitles-ru-annotated-v3
python3 scripts/validate_subtitle_cleanup.py
python3 scripts/recover_subtitle_times.py
python3 scripts/recover_subtitle_cue_times.py
python3 scripts/review_long_subtitle_times.py
python3 scripts/apply_subtitle_time_recovery.py
python3 scripts/validate_subtitle_corpus.py artifacts/opensubtitles-ru-recovered-v4
python3 scripts/validate_subtitle_time_recovery.py
python3 -m unittest discover -s tests -v
```

Python 3.12 или новее. Используется стандартная библиотека. Подготовка метаданных при необходимости получает каталог русского ZIP-архива и два файла IMDb, вместе около 286 MB в сжатом виде. Выбранные XML скачиваются выборочно и кэшируются.

Завершённый корпус сохраняется как снимок. Для новых прогонов укажи отдельные каталоги `--output`. Пути между этапами передаются через `--base`, `--lexical`, `--evidence` и `--root` по [описанию v4](../docs/TIME_RECOVERY.md).

В текущем каталоге `fragments.jsonl.gz` содержит окна для поиска, `sentences.jsonl.gz` — полную последовательность исходного текста, `selection.jsonl` — выбранные варианты, `curation.json` — закреплённые ручной проверкой привязки, `rejected.jsonl` — неподтверждённые кандидаты. Метаданные IMDb привязаны к версии и контрольным суммам сохранённого снимка.

## Повторить первый аудит объёма

Из корня репозитория, Python 3.12 или новее. Скрипты используют стандартную библиотеку.

```bash
python3 scripts/audit_opensubtitles.py --max-media 8000
python3 scripts/validate_subtitle_audit.py
```

Первый запуск обращается к серверу OPUS и выборочно скачивает файлы из архива. Повторный запуск использует проверенный кэш в `data/raw/opensubtitles-v2024-ru-audit/`. Это аудит доступности корпуса, выборка зависит от остановки после достижения порога.

В `artifacts/opensubtitles-ru-audit/` сохранены данные исторического аудита объёма с фильтрацией. Для поиска по всем диалогам используем текущий корпус с перекрывающимися окнами. В `manifests/` хранятся сводки и списки выбранных источников.
