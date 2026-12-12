"""Render five real local searches with the same Backend as the text UI."""
import argparse
from contextlib import closing
from html import escape
import json
from pathlib import Path
import sqlite3
from string import Template

from scripts.corpus_release import iter_documents, file_digest
from scripts.download_models import MODELS
from src.server import Backend


CASES = {
    "stq-0073": "Огурец", "stq-0039": "Фермер", "stq-0029": "Лайнер",
    "stq-0052": "Степлер", "stq-0150": "Сон",
}
DATA = Path("data/evaluation/queries-proxy-2026-11-24.jsonl")
PILOT = Path("artifacts/plot-pilot")


def queries():
    with DATA.open(encoding="utf-8") as lines:
        selected = {q["query_id"]: q for q in map(json.loads, lines)
                    if q["query_id"] in CASES and q["partition"] == "validation_proxy"
                    and q["usage"] == "synthetic_proxy"}
    if selected.keys() != CASES.keys():
        raise ValueError("Missing validation_proxy queries")
    return [selected[key] for key in CASES]


def work(row):
    title = row["title"]
    if row["target_scope"] == "episode":
        title = f'{row["series_title"]} · S{row["season"]:02d}E{row["episode"]:02d} · {title}'
    if row.get("year"):
        title += f' ({row["year"]})'
    return escape(title)


def render_case(query, catalog, answer):
    key = query["query_id"]
    expected = {(query.get("target_scope"), tid) for tid in query["acceptable_target_ids"]}
    targets = " / ".join(catalog[t] for t in sorted(expected))
    if query["expected_behavior"] == "abstain_insufficient_evidence":
        targets = "Недостаточно деталей для выбора фильма"
    elif query["expected_behavior"] != "retrieve" or not targets:
        raise ValueError(f"Unknown expectations for {key}")
    rows, rank = [], None
    for i, hit in enumerate(answer["hits"], start=1):
        right = (hit["target_scope"], hit["target_id"]) in expected
        if right and rank is None:
            rank = i
        badge = '<small>Цель</small>' if right else ""
        rows.append(f'<li><b>0{i}</b><div>{work(hit)}<code>{escape(hit["target_id"])}</code></div>{badge}</li>')
    decision = "Нет уверенного ответа"
    if answer["match"]:
        decision = "Выбран первый кандидат"
    if expected:
        outcome = f"Цель на {rank}-м месте" if rank else "Цель вне тройки"
    else:
        outcome = "Ложное срабатывание" if answer["match"] else "Ожидаемый отказ"
    print(key, outcome, decision, [hit["target_id"] for hit in answer["hits"]])
    return f"""
    <section class="{key}" aria-label="{CASES[key]}">
      <article>
        <h2>Описание сцены · {key}</h2>
        <blockquote>«{escape(query['text'])}»</blockquote>
        <div class="gold"><h2>По разметке</h2>{targets}</div>
      </article>
      <article class="card">
        <h2>Три кандидата <span>{outcome}</span></h2>
        <ol>{''.join(rows)}</ol>
        <div class="decision"><h2>Решение системы</h2>{decision}</div>
      </article>
    </section>"""


PAGE = Template("""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>ShortsTamer · Пять сцен</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--bg:#101111;--ink:#f3f4ed;--lime:#d2fc58;--line:#393b39;--gray:#b3b6b1}
body{margin:0 auto;width:min(1140px,91vw);font:16px/1.45 system-ui,sans-serif;color:var(--ink);background:var(--bg)}
header,.brand,li,h2{display:flex;align-items:center}
header,h2{justify-content:space-between;gap:12px}
header{padding:24px 0;border-bottom:1px solid var(--line)}
.brand{font-weight:770;letter-spacing:-.05em;gap:9px;font-size:23px}
svg,em,small,b{color:var(--lime)}
em{font-style:normal}
h1{font-size:clamp(38px,5.5vw,71px);letter-spacing:-.06em;line-height:1.04;margin:40px 0 15px}
p{color:var(--gray);margin:0;max-width:79ch}
h2,.tag,code,b,small{font:600 12px/1.45 ui-monospace,monospace}
h2,.tag{letter-spacing:.065em;text-transform:uppercase;color:var(--gray);margin:0}
main{margin:25px 0 32px}
input{position:absolute;width:1px;height:1px;opacity:0}
label{display:inline-block;cursor:pointer;margin:0 6px 9px 0;border-radius:26px;
border:1px solid var(--line);padding:10px 19px;font-size:15px;font-weight:650}
label:hover{border-color:var(--gray)}
input:checked+label{background:var(--lime);color:var(--bg);border-color:var(--lime)}
input:focus-visible+label{outline:2px solid white;outline-offset:3px}
section{display:none;grid-template-columns:1fr 1fr;gap:6%;margin-top:20px}
$selectors{display:grid}
article{min-width:0;overflow-wrap:anywhere;display:flex;flex-direction:column;padding:26px 0}
blockquote{font-size:clamp(24px,2.7vw,35px);line-height:1.23;letter-spacing:-.028em;font-weight:590;margin:24px 0 36px}
.card{background:#1b1d1c;border-radius:22px;border:1px solid var(--line);padding:26px 29px}
h2 span{letter-spacing:0;text-transform:none;font-size:13px;color:var(--ink);text-align:right}
ol{list-style:none;padding:0;margin:6px 0 14px}
li{gap:20px;padding:14px 0;font-weight:620;font-size:18px}
li+li{border-top:1px solid var(--line)}
b{font-size:20px;font-weight:450}
small{margin-left:auto;border:1px solid var(--lime);padding:2px 6px;border-radius:6px}
code{display:block;color:var(--gray);font-weight:400;margin-top:3px}
.gold,.decision{border-top:1px solid var(--line);padding-top:16px;margin-top:auto;font-size:18px;font-weight:600}
.gold h2,.decision h2{margin-bottom:5px}
footer{padding:19px 0 30px;border-top:1px solid var(--line);color:var(--gray);font-size:14px}
footer p{max-width:105ch;margin-top:7px}
footer code{overflow-wrap:anywhere}
@media(max-width:780px){
section{grid-template-columns:1fr;gap:17px;margin-top:12px}
article{padding:8px 0}.card{padding:20px}
.brand{font-size:20px}.tag{font-size:10px;text-align:right}
h1{margin-top:25px}label{padding:9px 13px;font-size:14px}
li{font-size:16px;gap:12px}blockquote{margin:15px 0 23px}
}
</style></head>
<body>
<header>
<div class="brand"><svg viewBox="0 0 42 38" width="36" height="34" fill="currentColor" aria-hidden="true">
<path d="M3 9 23 3v8L3 17zm0 14 20-6v8L3 31zm24-17 13 10-13 16Z"/></svg>ShortsTamer</div>
<div class="tag">Офлайн · запись выдачи</div></header>
<h1>Из какого это <em>фильма?</em></h1>
<p>Выберите сцену и сравните первые три результата с разметкой. Даже если нужное название в списке,
система может отказаться от однозначного ответа.</p>
<main aria-label="Сохранённые запросы">
$controls
$cases
</main>
<footer>
<strong>Гибридный поиск · BM25 + MiniLM INT8</strong> &nbsp; / &nbsp; $count фрагментов сюжетов
<p>Пять синтетических описаний из validation_proxy. Пилот собран с учётом целевых произведений.
Поиск выполнен заранее, без аудио и видео. Эти примеры не измеряют качество на реальных Shorts.</p>
<code>$release · queries-proxy-2026-11-24.jsonl</code>
</footer></body></html>""")


def build():
    for path, _, digest in MODELS:
        if path.startswith("encoder/") and file_digest(Path("models") / path) != digest:
            raise ValueError(f"Expected pinned INT8 encoder files, check {path}")
    samples = queries()
    needed = {tid for q in samples for tid in q["acceptable_target_ids"]}
    catalog = {(r["target_scope"], r["target_id"]): work(r)
               for r in iter_documents(PILOT) if r["target_id"] in needed}
    with closing(sqlite3.connect(":memory:")) as db:
        backend = Backend(PILOT, db, Path("artifacts/index-cache"), encoder=Path("models/encoder"))
        health = backend.health()
        if health["ranking"] != "hybrid" or not health["release_id"].startswith("plot-pilot-"):
            raise ValueError("Expected the plot pilot with hybrid retrieval")
        cases = [render_case(q, catalog, backend.find(q["text"])) for q in samples]
    controls = []
    for i, (key, name) in enumerate(CASES.items()):
        selected = " checked" if i == 0 else ""
        controls.append(f'<input type="radio" name="scene" id="{key}"{selected}><label for="{key}">{name}</label>')
    return PAGE.substitute(
        count=f'{health["documents"]:,}'.replace(",", " "), release=escape(health["release_id"]),
        controls="\n".join(controls), cases="".join(cases),
        selectors=",\n".join(f"#{key}:checked~.{key}" for key in CASES),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ShortsTamer-demo.html"))
    args = parser.parse_args()
    page = build()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(page, encoding="utf-8")
