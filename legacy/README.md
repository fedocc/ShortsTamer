# Предыдущие версии ShortsTamer

[Текущая версия](../README.md) · [Эксперименты V1–V3](../docs/DEFENSE.md) · [Методы](../docs/METHODS.md) · [Воспроизведение](../docs/REPRODUCE.md)

| Команда из корня проекта | Назначение |
|---|---|
| `python3 run.py --v3-demo` | Поиск V3 на порту 7344 |
| `python3 -S run.py --audit` | Проверка сохранённых результатов |
| `python3 run.py --complete --fresh` | Полный пересчёт в отдельном каталоге |

В [тесте V3](../docs/PROTOCOL_2025.md) правильный фильм есть в каталоге для 110 из 155 вопросов. На этих 110 вопросах гибрид BM25 и BGE дал 29 попаданий в десятку. В [общем сравнении](../docs/RETRIEVAL.md#пересказы-и-вопросы-о-фильмах) учитываются все 155 вопросов.

## Пилот и ноябрьский корпус

- `python3 run.py --pilot --serve --media` запускает [пилот](http://127.0.0.1:7340/) на порту 7340. Для текстового поиска опустите `--media`.
- `python3 run.py --pilot --fp32` повторяет [эксперименты пилота](../experiments/pilot/README.md) на 40 синтетических запросах.
- `python3 run.py --corpus artifacts/shortstamer-corpus-v1-2026-11-24` требует [локального выпуска](../docs/CORPUS_RELEASE.md). Для настройки используется `validation_proxy`, для отложенной оценки — `test_proxy`.

[Видео и изображения](../docs/MEDIA.md) · [Разметка клипов](../docs/CLIPS.md) · [Форма разметки](../tools/annotate.html) · [Демо без сервера](../docs/DEMO.md)
