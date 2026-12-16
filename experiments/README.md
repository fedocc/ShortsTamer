# Эксперименты

[Методика и результаты](../docs/RETRIEVAL.md) · [Обучение](../docs/RETRIEVAL.md#повторить-расчёты) · [Масштабирование](../docs/SCALING.md) · [Разметка](../docs/JUDGING.md)

| Задача | Сохранённые результаты |
|---|---|
| Поиск по описанию | [42 207 статей](retrieval/core/metrics.json) и [223 044 статьи](retrieval/wide/metrics.json) |
| Поиск по репликам | [Ранги 260 фрагментов](retrieval/spoken-test.json) и [сравнение методов](../docs/RETRIEVAL.md#русские-реплики) |
| Названия и номера серий | [Проверка панели](retrieval/panel-test.json) |
| Подписи Shorts | [Только статьи](retrieval/captions-public.json), [с субтитрами](retrieval/captions-local.json), [ограничения выборки](../docs/RETRIEVAL.md#сохранённые-подписи-shorts) |

Проверка сохранённых результатов без моделей и сети из корня проекта

```sh
python3 -S run.py --audit-v4
python3 -S run.py --audit
```

Для запуска нужны [деревья](retrieval/) и [модель базового каталога](defense/third-model.json). Новые прогоны сохраняйте в `experiments/runs/`.

[Ранние эксперименты](defense/README.md) · [Пилот](pilot/README.md) · [Запуск старых версий](../legacy/README.md)
