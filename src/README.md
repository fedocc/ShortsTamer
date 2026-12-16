# Как работает поиск

[Расширение](../extension-quick/session.js) собирает текст текущего ролика. [Сервер](server.py) принимает `POST /search`. Поле `text` содержит описание, `dialogue` — реплику, `refine` отмечает уточнение.

| Запрос | Отбор | Ранжирование |
|---|---|---|
| [Реплика](retrieval/dialogue.py) | До 48 совпадений по словам и ещё до 48 по вариантам окончаний | [10 признаков, 120 деревьев](retrieval/spoken.py) |
| [Описание](retrieval/candidates.py) | До 256 статей из семи списков, включая [BM25](bm25.py) и [BGE](bge.py) | [27 признаков, 24 дерева](retrieval/lambdamart.py) |

[Каскад](retrieval/cascade.py) может сразу вернуть подтверждённую цитату. При слабом совпадении [новые слова](../extension-quick/lookup.js) запускают повторный поиск. [Панель](../extension-quick/ranking.js) показывает до трёх вариантов. Для номера серии нужны субтитры или [описания эпизодов](retrieval/episodes.py).

## Код и данные

| Компонент | Модули |
|---|---|
| Запуск | [Сервер и данные](../scripts/reproduce.py), [сборка расширения](../scripts/build_quick.py) |
| Индексы | [Статьи](../scripts/wide_catalog.py), [субтитры](../scripts/dialogue_index.py), [эпизоды](../scripts/episode_index.py) |
| Обучение LambdaMART | [Статьи](../scripts/train_retrieval.py), [реплики](../scripts/train_spoken.py) |
| Медиа | [Распознавание речи](local_audio.py), [CLIP](movie_media.py), [галерея](trailer_gallery.py) |
| Оценка | [Поиск по статьям](../scripts/evaluate_retrieval.py), [реплики](../scripts/check_spoken.py), [панель](../scripts/replay_quick.cjs) |
| Эксперименты с индексом | [IVF](ivf.py), [PQ](product_quantization.py), [замеры](../scripts/defense_scale.py) |

[Параметры и команды](../docs/RETRIEVAL.md) · [Результаты](../experiments/README.md) · [Предыдущие версии](../legacy/README.md)
