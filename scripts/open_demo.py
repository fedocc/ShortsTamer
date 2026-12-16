"""Start the local demo or reuse an already running instance."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler
import webbrowser

BASE = "http://127.0.0.1:7340/"
LOCAL = build_opener(ProxyHandler({}))


def ready(release, base=BASE, ranking="hybrid", *, movie_pictures=False):
    try:
        with LOCAL.open(base + "health", timeout=1) as response:
            meta = json.loads(response.read(4096))
    except (URLError, TimeoutError, OSError, ValueError):
        return False
    return (isinstance(meta, dict) and meta.get("status") == "ok" and
            meta.get("release_id") == release and meta.get("ranking") == ranking and
            (not movie_pictures or demo_ready(meta)) and
            meta.get("audio") and meta.get("local_clip"))


def demo_ready(meta):
    return (meta.get("article_version") in (3, 4) and meta.get("movie_count") == 42207 and
            meta.get("movie_pictures") and meta.get("reference_movies") == 26 and
            meta.get("video_examples") == ["a", "b"] and meta.get("local_clip") and
            meta.get("audio") and isinstance(meta.get("image_samples"), list) and
            len(meta["image_samples"]) == 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Open the V4 search on port 7344")
    mode.add_argument("--defense", action="store_true", help="Open the full V4 gallery on port 7344")
    parser.add_argument("--no-browser", action="store_true", help="Only print the local URL")
    args = parser.parse_args()
    if args.defense or args.live:
        release = json.loads(Path("experiments/defense/third-model.json").read_text(encoding="utf-8"))["release_id"]
        ranking = "LambdaMART"
        base, web = "http://127.0.0.1:7344/", ""
        flags = ["--demo"] if args.defense else ["--live", "--media"]
    else:
        if __package__:
            from .pilot_sources import source_lock
        else:
            from pilot_sources import source_lock
        release = source_lock()["release_id"]
        base, web, flags, ranking = BASE, "lab", ["--pilot", "--serve", "--media"], "hybrid"

    def available():
        return ready(release, base, ranking, movie_pictures=args.defense)

    child = None
    if not available():
        print("Запускаю ShortsTamer. При первой сборке потребуется время.", flush=True)
        child = subprocess.Popen([sys.executable, "run.py", *flags])
        while not available():
            if child.poll() is not None:
                return child.returncode or 1
            time.sleep(.4)
    print("Поиск готов. Откройте", base, flush=True)
    if not args.no_browser:
        webbrowser.open(base + web)
    if child:
        print("Оставьте это окно открытым. Для остановки нажмите Ctrl+C.", flush=True)
        return child.wait()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
