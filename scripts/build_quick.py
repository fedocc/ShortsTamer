"""Build the single-action ShortsTamer variant without changing the research replay."""
from pathlib import Path
import json
import shutil
import sys
from quick_titles import build as build_titles

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "extension-quick"


def build(destination):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    for name in ("manifest.json", "capture.js", "description.js", "ranking.js", "lookup.js",
                 "session.js", "popup.html", "popup.js", *manifest["icons"].values()):
        shutil.copyfile(SOURCE / name, destination / name)
    catalog = json.dumps(build_titles(), ensure_ascii=False, separators=(",", ":"))
    titles = (SOURCE / "titles.js").read_text(encoding="utf-8")
    (destination / "titles.js").write_text("const shortsTitles = " + catalog + ";\n" + titles, encoding="utf-8")
    # Share the tested loopback-only protocol, size limits and image validation.
    shutil.copyfile(ROOT / "extension-yandex" / "background.js", destination / "background.js")
    # Keep the sheet private to the shadow root; no page-readable extension URLs.
    css = (SOURCE / "panel.css").read_text(encoding="utf-8")
    panel = (SOURCE / "panel.js").read_text(encoding="utf-8")
    (destination / "panel.js").write_text("const shortsStyle = " + json.dumps(css, ensure_ascii=False)
                                          + ";\n" + panel, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "ShortsTamer")
