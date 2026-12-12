"""Package only compact non-media evidence in a new directory for the offline audit."""
import argparse
import json
from pathlib import Path
import shutil

from .corpus_release import file_digest


def jsonl(destination, rows):
    with destination.open("w", encoding="utf-8") as f:
        for record in rows:
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False), file=f)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pack_scale(source, output, prefix=""):
    data = read(source)
    trials = data.pop("trials", None)
    if trials:
        jsonl(output / (prefix + "scale-queries.jsonl"), trials)
    (output / (prefix + "scale.json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")


def package(source, output, *, msrd=None, baseline=None, cold=None, cold_fp32=None, hardware=None,
            study=None, videos=None, gallery=None, third=None, server=None, disjoint=None):
    external = msrd or source
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty evidence directory")
    for precision in ("int8", "fp32"):
        stats = external / f"msrd-{precision}.json"
        if not stats.exists() and precision == "fp32":
            continue
        shutil.copyfile(stats, output / stats.name)
        jsonl(output / f"msrd-{precision}-ranks.jsonl", read(external / f"msrd-{precision}-rankings.json"))
    questions = read(external / "msrd-questions.json")
    rows = (dict(query_id=q["query_id"], text=q["text"], other=q["other"],
                 votes={k: [q["primary"][k], q["secondary"][k]] for k in sorted(q["grades"])}) for q in questions)
    jsonl(output / "msrd-votes.jsonl", rows)
    shutil.copyfile(external / "system.json", output / "msrd-system.json")
    if source is not None:
        pack_scale(source / "scale.json", output)
        for name in ("model", "corpus", "resources", "trec", "system", "transfer", "latency", "pool-signature"):
            shutil.copyfile(source / f"{name}.json", output / f"{name}.json")
        for path, name in ((cold, "build-int8"), (cold_fp32, "build-fp32"),
                           (baseline, "baseline"), (hardware, "hardware")):
            if path:
                data = read(path)
                if name.startswith("build-"):
                    if (data["corpus_release_id"] != read(output / "corpus.json")["release_id"]
                            or data["cache"]["dense"] is not False
                            or data["encoder"] != ("models/encoder" if name.endswith("int8") else "models/encoder-fp32")):
                        raise ValueError(f"Wrong or warm index build: {name}")
                (output / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                                allow_nan=False) + "\n", encoding="utf-8")
        for split in ("dev", "test"):
            jsonl(output / f"{split}-ranks.jsonl", read(source / f"{split}-rankings.json"))
        # No source prompts, plots, user identifiers or media. Compact order and ID references only.
        jsonl(output / "pool-order.jsonl", read(source / "pool-rankings.json"))
        from .review_pack import AI_GRADES, ai_review
        if read(AI_GRADES)["signature"] == read(output / "pool-signature.json")["signature"]:
            (output / "passage-ai.json").write_text(json.dumps(ai_review(output), ensure_ascii=False, indent=2)
                                                    + "\n", encoding="utf-8")
        else:
            print("Passage pool changed. Skipping incompatible AI labels. Grade the new review.html separately.")
        fp = source / "fp32"
        if fp.exists():
            pack_scale(fp / "scale.json", output, "fp32-")
            for name in ("model", "resources", "trec", "transfer", "latency", "fixed-precision"):
                shutil.copyfile(fp / f"{name}.json", output / f"fp32-{name}.json")
            for split in ("dev", "test", "fixed"):
                name = "fixed-ranks" if split == "fixed" else f"{split}-rankings"
                jsonl(output / f"fp32-{split}-ranks.jsonl", read(fp / f"{name}.json"))
    if disjoint is not None:
        if source is None:
            raise ValueError("The disjoint comparison requires the 2023 development sample")
        for name in ("disjoint.json", "disjoint-ranks.jsonl"):
            shutil.copyfile(disjoint / name, output / name)
    if source and (study or videos or disjoint):
        # These controls use the frozen V1, even if a refit on another CPU rounds differently.
        original = Path("experiments/defense/model.json")
        if file_digest(original) != file_digest(output / "model.json"):
            shutil.copyfile(original, output / "reference-model.json")
    if study is not None:
        pack_scale(study / "movie-scale.json", output, "movie-")
        for name in ("model", "resources", "cohort", "transfer", "dev", "real", "synthetic"):
            shutil.copyfile(study / f"movie-{name}.json", output / f"movie-{name}.json")
        for group in ("dev", "real", "synthetic"):
            filename = f"movie-{group}-ranks.jsonl"
            shutil.copyfile(study / filename, output / filename)
    if third is not None:
        if study is None:
            raise ValueError("The V3 audit requires V2 data")
        pack_scale(third / "third-scale.json", output, "third-")
        for name in ("model", "resources", "cohort", "transfer", "dev", "community", "elicited"):
            shutil.copyfile(third / f"third-{name}.json", output / f"third-{name}.json")
        for group in ("dev", "community", "elicited"):
            for kind in ("ranks", "decisions"):
                filename = f"third-{group}-{kind}.jsonl"
                shutil.copyfile(third / filename, output / filename)
        v2 = Path("experiments/defense/movie-model.json")
        if file_digest(v2) != file_digest(output / "movie-model.json"):
            shutil.copyfile(v2, output / "reference-movie-model.json")
    if videos is not None:
        for filename in ("video.json", "video-ranks.jsonl"):
            shutil.copyfile(videos / filename, output / filename)
        if (videos / "video-v2.json").exists():
            if third is None:
                raise ValueError("Video transfer requires V2 and V3 in the same audit")
            frozen = Path("experiments/defense/third-model.json")
            if file_digest(frozen) != file_digest(output / "third-model.json"):
                shutil.copyfile(frozen, output / "reference-third-model.json")
            for version in (2, 3):
                for suffix in (".json", "-ranks.jsonl"):
                    name = f"video-v{version}{suffix}"
                    shutil.copyfile(videos / name, output / name)
    if gallery is not None:
        for filename in ("gallery.json", "gallery-ranks.jsonl"):
            shutil.copyfile(gallery / filename, output / filename)
    if server is not None:
        if third is None or gallery is None:
            raise ValueError("Both movie models and a full gallery are required for an HTTP replay")
        for version in (2, 3):
            for name in (f"serve-v{version}-text.json", f"serve-v{version}-media.json", f"http-v{version}.json"):
                shutil.copyfile(server / name, output / name)
        for kind in ("text", "media"):
            name = f"serve-v3-full-{kind}.json"
            shutil.copyfile(server / name, output / name)
        from .extension_evidence import pack
        pack(server / "extension.jsonl", output / "extension-replay.json")
    hashes = {p.name: file_digest(p) for p in sorted(output.iterdir())}
    (output / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--msrd", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--cold", type=Path)
    parser.add_argument("--cold-fp32", type=Path)
    parser.add_argument("--hardware", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--third", type=Path)
    parser.add_argument("--disjoint", type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.msrd or args.source):
        parser.error("Provide a full run or MSRD run")
    package(**vars(args))
