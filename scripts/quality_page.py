"""Show the V4 benchmark in the local UI or export an offline, dependency-free HTML page."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "retrieval"


def payload(folder=ROOT / "experiments/retrieval"):
    spoken = json.loads((folder / "spoken-test.json").read_bytes())
    reports = json.loads((folder / "wide/metrics.json").read_bytes())
    out = {"speech": {k: spoken[k] for k in ("short", "more", "independent_groups")},
           "budget": json.loads((folder / "spoken-budget.json").read_bytes())}
    panel = json.loads((folder / "panel-test.json").read_bytes())["groups"]
    out["panel"] = {name: sum(row[name] for row in panel.values())
                    for name in ("n", "short", "more", "improved", "lost", "confirmed", "wrongConfirmation")}
    episodes = panel["episode"]["episodes"]
    out["panel"].update(episodes=panel["episode"]["n"], correct=episodes["correct"],
                        shown=episodes["shown"] + panel["movie"].get("unexpectedEpisode", 0))
    for key in ("community", "elicited"):
        r = reports[key]
        out[key] = {field: r["all"][field] for field in ("n", "v3", "hybrid", "proposal", "v4")}
        out[key].update(common=r["common"]["n"], additional=r["additional"]["n"], paired=r["paired"]["v3"])
    return out


def standalone():
    def read(name):
        return (ASSETS / f"quality.{name}").read_text(encoding="utf-8")
    page = read("html")
    page = page.replace('<link rel="stylesheet" href="/quality.css">', "<style>"+read("css")+"</style>")
    page = page.replace('<script defer src="/quality.js"></script>', "")
    data = json.dumps(payload(), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    body = f'<script type="application/json" id="evidence">{data}</script>'
    return page.replace("</body>", body+"<script>"+read("js")+"</script></body>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    from .audit_retrieval import audit
    audit()
    document = standalone()
    with args.out.open("x", encoding="utf-8") as file:
        file.write(document)
