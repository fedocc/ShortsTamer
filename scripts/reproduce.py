"""Run from the root of the project. Outputs are local and excluded from Git."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .corpus_release import file_digest, load_manifest

PILOT = Path("artifacts/plot-pilot")
REFERENCE = Path("data/manifests/corpus-release-2026-11-24.json")
DEFAULT = Path("artifacts/shortstamer-corpus-v1-2026-11-24")
INDEXED = {"plot_chunk", "subtitle_fragment"}


def verify_reference(path):
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if not (path / "manifest.json").is_file():
        raise ValueError(f"{path} lacks manifest.json. Supply the original files or explicitly choose --pilot.")
    manifest = load_manifest(path)
    if manifest["release_id"] != expected["release_id"] or manifest["files"] != expected["files"]:
        raise ValueError("The reference release must match the pinned November manifest.")
    for entry in expected["files"]:
        if entry["record_type"] in INDEXED:
            item = path / entry["path"]
            if not item.is_file() or file_digest(item) != entry["sha256"]:
                raise ValueError(f"Missing file or checksum mismatch: {item}")
    return path


def prepare(args):
    if not args.pilot:
        return verify_reference(args.corpus or DEFAULT)
    from .build_pilot import SNAPSHOT, build, verify_release
    if not (PILOT / "manifest.json").exists():
        build(PILOT)
    meta = load_manifest(PILOT)
    if meta["release_id"] != SNAPSHOT["release_id"]:
        raise ValueError("Use the pinned pilot in artifacts/plot-pilot.")
    verify_release(PILOT, meta)
    return PILOT


def execute(args, corpus, cache):
    from .download_models import MODELS, obtain
    # The demo uses exact hybrid retrieval over embeddings from the INT8 encoder.
    for name, url, checksum in MODELS:
        if name.startswith("encoder-fp32/") and not args.fp32:
            continue
        if name.startswith("reranker/") and args.serve and not args.rerank:
            continue
        obtain(Path("models") / name, url, checksum)
    common = ["--corpus", str(corpus), "--cache-dir", str(cache)]
    rerank = ["--reranker", "models/reranker"]
    if args.serve:
        cmd = [sys.executable, "-m", "src.server", *common, "--port", str(args.port),
               "--encoder", "models/encoder"]
        if args.media:
            sources = Path(__file__).with_name("media_models.json")
            for name, url, checksum in json.loads(sources.read_text(encoding="utf-8")):
                obtain(Path("models") / name, url, checksum)
            cmd += ["--local-clip", "models/clip", "--whisper", "models/whisper"]
            references = Path("artifacts/visual-input/references.jsonl")
            if references.is_file():
                cmd += ["--references", str(references)]
        subprocess.run(cmd + (rerank if args.rerank else []), check=True)
        return
    directory = args.output_dir or Path("experiments/runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(exist_ok=True, parents=True)
    variants = [("int8", "models/encoder")]
    if args.fp32:
        variants.append(("fp32", "models/encoder-fp32"))
    prefix = "graded" if args.judgments else "clips" if args.queries else "pilot" if args.pilot else "validation"
    files = [directory / f"{prefix}-{tag}.json" for tag, _ in variants]
    if any(path.exists() for path in files):
        raise ValueError("Output already exists. Choose a new --output-dir.")
    for path, (_, encoder) in zip(files, variants):
        cmd = [sys.executable, "-m", "src.cli", *common, "--encoder", encoder, *rerank]
        if args.judgments:
            result = subprocess.run(cmd + ["graded", args.queries, args.judgments],
                                    capture_output=True, encoding="utf-8")
            if result.returncode:
                raise ValueError(result.stderr.strip())
            report = json.loads(result.stdout)
            report["query_file_sha256"] = file_digest(args.queries)
            report["judgments_sha256"] = file_digest(args.judgments)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        else:
            cmd += ["benchmark", "--repeats", str(args.repeats), "--output", str(path)]
            if args.queries:
                cmd += ["--queries", args.queries]
            elif args.pilot:
                cmd.append("--pilot")
            subprocess.run(cmd, check=True)
        print(f"Saved {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true", help="V4 LambdaMART search on 7344. Add --media for local CLIP and audio")
    source.add_argument("--demo", action="store_true", help="V4 with the full reference gallery and examples on 7344")
    source.add_argument("--v3-demo", action="store_true", help="Reproduce the original V3 gallery on port 7344")
    p.add_argument("--core-only", action="store_true", help="V4 without supplementary TREC articles")
    local = p.add_mutually_exclusive_group()
    local.add_argument("--dialogue-index", type=Path, help="Local all-layer SQLite subtitle index for V4")
    local.add_argument("--dialogue-corpus", type=Path, help="Build a missing V4 dialogue index from your release")
    p.add_argument("--episodes", action="store_true", help="Prepare the optional TVmaze episode index if missing")
    source.add_argument("--complete", action="store_true", help="BM25, three retrieval studies, videos and offline audit")
    source.add_argument("--disjoint", action="store_true", help="Control without overlapping plot passages")
    source.add_argument("--third", action="store_true", help="Select on real 2024 questions and test on TREC 2025")
    source.add_argument("--study", action="store_true", help="Second iteration on disjoint TREC 2024 movies")
    source.add_argument("--videos", action="store_true", help="Evaluate 29 fixed Commons trailer excerpts")
    source.add_argument("--gallery", action="store_true", help="Compare new trailer shots with repeated scenes")
    source.add_argument("--baseline", action="store_true", help="Standalone scalar BM25 on MSRD and TREC")
    source.add_argument("--defense", action="store_true", help="CMU + TREC, index analysis and MSRD")
    source.add_argument("--msrd", action="store_true", help="Only the human-rated MSRD candidate study")
    p.add_argument("--compare-articles", action="store_true", help="Replay --videos with V2 and V3 text search too")
    p.add_argument("--review-dir", type=Path, help="Score an exported pool against an existing --defense run")
    source.add_argument("--pilot", action="store_true", help="Use the public, target-selected plot pilot")
    source.add_argument("--corpus", type=Path, help="Reference release (24 Nov, validated against Git)")
    p.add_argument("--media", action="store_true", help="Prepare and enable Whisper and CLIP on the local server")
    p.add_argument("--serve", action="store_true", help="Serve the UI instead of measuring")
    p.add_argument("--rerank", action="store_true", help="Enable the experimental cross-encoder in the UI")
    p.add_argument("--port", type=int, help="Local port (7344 for --live and demos, otherwise 7340)")
    p.add_argument("--fp32", action="store_true", help="Also measure the reference FP32 encoder")
    p.add_argument("--fresh", action="store_true", help="Start with a temporary empty index cache")
    p.add_argument("--shared-build", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--queries", type=Path, help="Clip prefixes or full queries with --judgments")
    p.add_argument("--judgments", type=Path, help="Complete pooled grades for the INT8 profile")
    args = p.parse_args()
    args.cascade = args.live or args.demo
    args.demo = args.demo or args.v3_demo
    if (args.dialogue_index or args.dialogue_corpus or args.core_only or args.episodes) and not args.cascade:
        p.error("V4 catalog options require --live or --demo")
    if args.port is None:
        args.port = 7344 if args.demo or args.live else 7340
    if args.demo or args.live:
        if (args.output_dir or args.queries or args.judgments or args.fresh or args.fp32 or args.repeats != 1
                or args.rerank or args.review_dir or args.shared_build or args.compare_articles):
            p.error("Live search and demo flags cannot be combined with evaluation options")
        args.serve = args.third = True
        args.media = args.media or args.demo
    if args.compare_articles and not args.videos:
        p.error("--compare-articles requires --videos")
    if args.shared_build and (not args.fresh or not args.shared_build.is_dir() or
                              not any((args.baseline, args.defense, args.study, args.third, args.videos, args.gallery, args.disjoint))):
        p.error("A shared build requires a temporary directory for the current --fresh study")
    if (args.complete or args.disjoint) and (args.fp32 or args.repeats != 1 or args.queries or args.judgments or args.serve
                          or args.media or args.rerank or args.review_dir or args.port != 7340):
        p.error("Use --complete or --disjoint, optionally with --fresh and --output-dir PATH")
    if (args.third or args.study or args.videos or args.gallery) and (args.fp32 or args.repeats != 1 or args.queries or args.judgments
                                       or args.rerank or args.review_dir or (args.serve and args.fresh)
                                       or (args.serve and not (args.study or args.third))):
        p.error("Use --third or --study [--serve [--media]], --videos or --gallery. Only evaluations support --fresh.")
    if args.baseline and (args.fp32 or args.repeats != 1 or args.queries or args.judgments or args.serve
                          or args.media or args.rerank or args.review_dir):
        p.error("Use --baseline [--fresh] [--output-dir PATH] to measure BM25 only.")
    if args.repeats < 1 or not 1 <= args.port <= 65535:
        p.error("Expected positive --repeats and port 1..65535")
    if args.serve and (args.fp32 or args.queries or args.judgments or args.repeats != 1 or args.output_dir):
        p.error("--serve cannot be used with evaluation flags")
    if args.pilot and args.queries:
        p.error("--pilot only measures validation_proxy. Use src.cli for a custom diagnostic on a named corpus.")
    if args.media and not args.serve:
        p.error("--media requires --serve")
    if args.rerank and not args.serve:
        p.error("--rerank is for the UI. Benchmarks already include reranking.")
    if args.review_dir and (not args.defense or not args.judgments or args.fresh or args.fp32 or args.output_dir):
        p.error("--review-dir requires --defense --judgments and an existing run, without rebuilding")
    if (args.msrd or args.defense) and (args.queries or args.repeats != 1 or args.rerank
                                        or (args.serve and args.fresh)
                                        or (args.msrd and (args.judgments or args.serve or args.fresh))):
        p.error("Use --defense [--fresh] [--fp32] or --defense --serve, or --msrd [--fp32]")
    if args.judgments and not args.defense and (not args.queries or args.fp32 or args.repeats != 1):
        p.error("Use --queries with --judgments. Each model needs its own complete pool.")
    for k, v in {"OMP_NUM_THREADS":"3", "VECLIB_MAXIMUM_THREADS":"3", "LOKY_MAX_CPU_COUNT":"4",
                 "TOKENIZERS_PARALLELISM":"false"}.items():
        os.environ.setdefault(k, v)
    try:
        if args.demo:
            from .prepare_demo import prepare_demo
            prepare_demo(args.port)
        if args.complete:
            from .complete import execute as complete
            return complete(args)
        if args.disjoint:
            from .disjoint import execute as disjoint
            return disjoint(args)
        if args.gallery:
            from .gallery_study import execute as recuts
            return recuts(args)
        if args.third:
            from .third_study import execute as final_study
            return final_study(args)
        if args.study:
            from .scene_study import execute as study
            return study(args)
        if args.videos:
            from .trailers import execute as videos
            return videos(args)
        if args.baseline:
            from .defense_baseline import execute as run_baseline
            return run_baseline(args)
        if args.defense or args.msrd:
            from .defense import execute as run_defense
            return run_defense(args)
        corpus = prepare(args)
        if args.fresh:
            with TemporaryDirectory(prefix="shortstamer-") as tmp:
                execute(args, corpus, Path(tmp))
        else:
            execute(args, corpus, Path("artifacts/index-cache"))
    except (OSError, ValueError, ImportError) as error:
        p.error(str(error))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
