# ShortsTamer

[Презентация в браузере](https://raw.githubusercontent.com/fedocc/ShortsTamer/main/docs/presentation/ShortsTamer.html) · [PowerPoint](ShortsTamer.pptx) · [Без анимации](ShortsTamer-static.pptx) · [Демо, 28 с](ShortsTamer-28s.mp4)

Скачайте [ShortsTamer.html](ShortsTamer.html) и откройте в браузере. Видео встроено. Пробел переключает слайды, **F** включает полный экран, **G** открывает оглавление, **N** показывает источники.

[Схема поиска](ShortsTamer-search.png) · [Пример работы LambdaMART](ShortsTamer-model.html) · [Формулы](tex/metrics.tex)

## Последний слайд

На слайде 16 нажмите **Shift+V** для замены видео и **Shift+S** для сохранения копии HTML. Для правки кода измените [разметку](finale/slide.html), [стили](finale/slide.css) или [плеер](finale/slide.js). Из корня проекта пересоберите HTML и сохраните его вместе с исходниками.

```sh
node docs/presentation/finale/build.mjs
```

## Монтаж

[Исходная запись](ShortsTamer-Demo.mp4) · [Полная версия](ShortsTamer-120s.mp4) · [Таймкоды](finale/cuts.json)

Для сборки двух роликов из записей нужны Node.js и FFmpeg с libx264. Флаг `--short` оставляет только короткую версию.

```sh
cd docs/presentation
node finale/make-demo.mjs ShortsTamer-Demo.mp4 render
```
