"""Build timestamp-safe local transcripts for benchmark and blind pooled judgments."""
import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.parse import urlsplit


SECONDS = (2, 5, 10, 15, 30)
SCOPES = ("movie", "episode", "episode_group", "series")
BEHAVIORS = ("retrieve", "abstain_out_of_catalog", "abstain_insufficient_evidence")
PARTITIONS = ("dev", "test")


def _string(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _validate(clip):
    if not isinstance(clip, dict):
        raise ValueError("expected a JSON object")
    if clip.get("usage", "manual_clip") != "manual_clip" or clip.get("split") == "smoke_only":
        raise ValueError("use only manually annotated clips, not technical or proxy data")
    for field in ("clip_id", "family_id"):
        if not _string(clip.get(field)):
            raise ValueError(f"{field} must be a nonempty string without outer whitespace")
    if clip.get("partition") not in PARTITIONS:
        raise ValueError("set partition to dev or test")
    if ("source_url" in clip) == ("ref" in clip):
        raise ValueError("provide either a source_url or a local ref")
    if "source_url" in clip:
        url = clip["source_url"]
        if not _string(url) or any(c.isspace() for c in url):
            raise ValueError("invalid source_url")
        parsed = urlsplit(url)
        if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username is not None:
            raise ValueError("source_url needs an HTTP(S) URL without credentials")
    elif not _string(clip["ref"]):
        raise ValueError("empty ref")

    kind = clip.get("expected_behavior", "retrieve")
    if kind not in BEHAVIORS:
        raise ValueError("unknown expected_behavior")
    targets = clip.get("acceptable_target_ids")
    if kind == "retrieve":
        if clip.get("target_scope") not in SCOPES:
            raise ValueError("retrieve needs one explicit target_scope")
        if (not isinstance(targets, list) or not targets or not all(_string(t) for t in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("retrieve needs distinct nonempty acceptable_target_ids")
    elif targets not in (None, []) or clip.get("target_scope") is not None:
        raise ValueError("abstentions cannot have retrieval targets or scope")

    duration = clip.get("duration_ms")
    if type(duration) is not int or duration < 1:
        raise ValueError("duration_ms must be a positive integer")
    if not isinstance(clip.get("segments"), list):
        raise ValueError("segments must be a list, possibly empty for silent clips")
    last_start, seen = -1, set()
    for i, segment in enumerate(clip["segments"], 1):
        if not isinstance(segment, dict):
            raise ValueError(f"segment {i}: expected an object")
        start, end, text = (segment.get(k) for k in ("start_ms", "end_ms", "text"))
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= duration:
            raise ValueError(f"segment {i}: need 0 <= start_ms < end_ms <= duration_ms")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"segment {i}: expected nonempty speech")
        if start < last_start or (start, end, text.strip()) in seen:
            raise ValueError(f"segment {i}: duplicate or out of order")
        last_start = start
        seen.add((start, end, text.strip()))


def _check_collection(clips):
    ids, sources, families, targets = set(), set(), {}, {}
    for i, clip in enumerate(clips, 1):
        try:
            _validate(clip)
            partition, family = clip["partition"], clip["family_id"]
            source = clip.get("ref", clip.get("source_url"))
            if clip["clip_id"] in ids or source in sources:
                raise ValueError("duplicate clip_id or source")
            ids.add(clip["clip_id"])
            sources.add(source)
            if families.setdefault(family, partition) != partition:
                raise ValueError("family split between dev and test")
            for target in clip.get("acceptable_target_ids") or ():
                if targets.setdefault(target, (family, clip["target_scope"])) != (family, clip["target_scope"]):
                    raise ValueError("same target appears with different family or scope")
        except ValueError as error:
            raise ValueError(f"clip {i}: {error}") from error


def _transcript(clip, cutoff_ms):
    # Overlapping speakers are fine. Never expose an unfinished utterance,
    # even partially, by estimating word boundaries on the full transcript.
    return " ".join(s["text"].strip() for s in clip["segments"] if s["end_ms"] <= cutoff_ms)


def prepare(clips, partition="test", paired_only=False):
    """Validate all splits together, emit only the selected one. No source refs leave this function."""
    clips = list(clips)
    _check_collection(clips)
    selected = [c for c in clips if c["partition"] == partition]
    if not selected:
        raise ValueError(f"no clips for partition {partition}")
    stats = {str(s): dict(too_short=0, eligible=0, no_completed_speech=0, with_text=0,
                          emitted=0, positive=0, unchanged_from_previous=0) for s in SECONDS}
    prefixes, full = [], []
    paired_count = 0
    for clip in selected:
        clip_id = clip["clip_id"]
        kind = clip.get("expected_behavior", "retrieve")
        complete = _transcript(clip, clip["duration_ms"])
        if complete:
            # One request per nonempty clip with no source, family or label in the blind file.
            full.append({"query_id": clip_id, "text": complete})
        paired = (clip["duration_ms"] >= SECONDS[-1] * 1000 and bool(_transcript(clip, SECONDS[0] * 1000)))
        paired_count += int(paired)
        previous = None
        for seconds in SECONDS:
            status = stats[str(seconds)]
            cutoff = seconds * 1000
            if clip["duration_ms"] < cutoff:
                status["too_short"] += 1
                continue
            status["eligible"] += 1
            text = _transcript(clip, cutoff)
            if not text:
                status["no_completed_speech"] += 1
                continue
            status["with_text"] += 1
            if paired_only and not paired:
                continue
            status["unchanged_from_previous"] += int(text == previous)
            previous = text
            status["emitted"] += 1
            row = {"query_id": f"{clip_id}@{seconds}s", "clip_id": clip_id, "family_id": clip["family_id"],
                   "partition": partition, "usage": "manual_clip", "duration_seconds": seconds,
                   "text": text, "expected_behavior": kind}
            if kind == "retrieve":
                status["positive"] += 1
                row.update(target_scope=clip["target_scope"], acceptable_target_ids=clip["acceptable_target_ids"])
            prefixes.append(row)

    for stat in stats.values():
        stat["coverage"] = stat["with_text"] / stat["eligible"] if stat["eligible"] else None
    report = {"partition": partition, "clips": len(selected), "families": len({c["family_id"] for c in selected}),
              "paired_only": paired_only, "paired_clips": paired_count,
              "behaviors": dict(Counter(c.get("expected_behavior", "retrieve") for c in selected)),
              "scopes": dict(Counter(c["target_scope"] for c in selected if c.get("target_scope"))),
              "silent_clips": len(selected) - len(full), "full_queries": len(full),
              "prefix_queries": len(prefixes), "by_duration": stats}
    return prefixes, full, report


def _read(source):
    clips = []
    with source.open(encoding="utf-8-sig") as file:
        for i, line in enumerate(file, 1):
            try:
                clips.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {i}") from error
    return clips


def _jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _prompt(partition):
    # No clipboard, URL fetch or log of source metadata.
    print("Только разрешённые ролики. Вводите времена в миллисекундах от начала ролика.")
    row = {"clip_id": input("ID клипа > ").strip(), "family_id": input("ID семейства > ").strip(),
           "partition": partition, "duration_ms": int(input("Длительность, мс > ")), "segments": []}
    ref = input("Локальная метка или ссылка > ").strip()
    row["source_url" if ref.startswith(("https://", "http://")) else "ref"] = ref
    kind = input("Цель (retrieve, abstain_out_of_catalog, abstain_insufficient_evidence) > ").strip()
    row["expected_behavior"] = kind
    if kind == "retrieve":
        row["target_scope"] = input("Уровень (movie, episode, episode_group, series) > ").strip()
        row["acceptable_target_ids"] = [s.strip() for s in input("Допустимые ID через запятую > ").split(",")]
    print("По одной реплике в формате «начало конец текст». Пустая строка завершает ввод.")
    while (line := input("> ").strip()):
        start, end, text = line.split(maxsplit=2)
        row["segments"].append({"start_ms": int(start), "end_ms": int(end), "text": text})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="private clip JSONL, one record per line")
    parser.add_argument("--partition", choices=PARTITIONS, default="test")
    parser.add_argument("--add", action="store_true", help="append one manually entered clip")
    parser.add_argument("--queries", type=Path, help="prefixes for benchmark")
    parser.add_argument("--paired-only", action="store_true", help="constant cohort across all five durations")
    parser.add_argument("--full-queries", type=Path, help="one full unlabeled query per nonempty clip for pool")
    parser.add_argument("--report", type=Path, help="coverage JSON, defaults to QUERIES.coverage.json")
    args = parser.parse_args()
    if args.add and (args.queries or args.full_queries or args.report or args.paired_only):
        parser.error("--add cannot be combined with export flags")
    if not args.add and not args.queries:
        parser.error("provide --queries or use --add")
    try:
        if args.add:
            clips = _read(args.source) if args.source.exists() else []
            row = _prompt(args.partition)
            _check_collection(clips + [row])
            args.source.parent.mkdir(parents=True, exist_ok=True)
            with args.source.open("a+b") as output:
                if output.tell():
                    output.seek(-1, 2)
                    if output.read() != b"\n":
                        output.write(b"\n")
                output.write(_jsonl([row]).encode())
            print("Запись добавлена.")
            return
        prefixes, full, report = prepare(_read(args.source), args.partition, args.paired_only)
        outputs = [(args.queries, _jsonl(prefixes)),
                   (args.report or args.queries.with_suffix(".coverage.json"),
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n")]
        if args.full_queries:
            outputs.append((args.full_queries, _jsonl(full)))
        paths = {path.resolve() for path, _ in outputs}
        if len(paths) != len(outputs) or any(path.exists() for path in paths):
            parser.error("provide distinct new output paths; existing files are preserved")
        for path, value in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as file:
                file.write(value)
        print(f"Клипов {report['clips']}, префиксов {len(prefixes)}, без реплик {report['silent_clips']}.")
        if not prefixes:
            print("Нет подходящих префиксов. Проверьте покрытие перед запуском benchmark.")
    except (ValueError, OSError, EOFError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
