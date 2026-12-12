"""Start each stage in a separate process, share only the indexes of this run and audit the result."""
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .audit_defense import audit
from .save_defense import package


STAGES = (("bm25", "--baseline"), ("defense", "--defense", "--fp32"), ("movies", "--study"),
          ("third", "--third"), ("video", "--videos", "--compare-articles"), ("gallery", "--gallery"),
          ("disjoint", "--disjoint"))


def execute(args):
    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("suite-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose a new, empty --output-dir. No existing results will be replaced in {out}")
    print("Writing results under", out, flush=True)
    durations = {}
    begin = perf_counter()
    # Separate interpreters keep peak RSS independent. Empty derived caches only once, so V2
    # and the video baselines can reuse the newly built and verified V1 vectors in this run.
    with (TemporaryDirectory(prefix="shortstamer-suite-") if args.fresh else nullcontext()) as tmp:
        shared = ["--fresh", "--shared-build", tmp] if tmp else []
        for n, (folder, *flags) in enumerate(STAGES, start=1):
            print(f"\n[{n}/{len(STAGES)}] {' '.join(flags)}", flush=True)
            t0 = perf_counter()
            subprocess.run([sys.executable, "-u", "-m", "scripts.reproduce", *flags, *shared,
                            "--output-dir", str(out / folder)], check=True)
            durations[folder] = perf_counter() - t0
    destination = out / "evidence"
    package(out / "defense", destination, baseline=out / "bm25" / "baseline.json",
            study=out / "movies", third=out / "third", videos=out / "video", gallery=out / "gallery",
            disjoint=out / "disjoint")
    audit(destination)
    summary = dict(fresh=bool(args.fresh), stages_seconds=durations, total_seconds=perf_counter() - begin)
    (out / "completed.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Audited evidence:", destination, "\nOffline review:", out / "defense" / "review.html", flush=True)
