"""Audit measured startup, RSS, local HTTP results, and image stability without loading models."""
from pathlib import Path

from .aligned import aligned
from .audit_defense import read, require
from .corpus_release import file_digest, read_rows
from .extension_evidence import verify
from .trailer_metrics import times


def audit_server(path):
    for generation, prefix, groups in ((2, "movie", ("real",)), (3, "third", ("community", "elicited"))):
        checkpoint = path / (prefix+"-model.json")
        chosen = read(checkpoint)["selected"]
        profiles = ("text", "media") if generation == 2 else ("text", "media", "full-text", "full-media")
        for kind in profiles:
            flag = kind.endswith("media")
            data = read(path / f"serve-v{generation}-{kind}.json")
            require(data["deployment"] == generation and data["checkpoint_sha256"] == file_digest(checkpoint)
                    and data["transfer_sha256"] == file_digest(Path("data/evaluation/tot23-transfer.json"))
                    and data["media"] == flag and data["method"] == chosen, "Wrong server checkpoint or profile")
            require(0 < data["ready_peak_bytes"] <= data["peak_bytes"] and data["ready_seconds"] > 0
                    and data["reference_movies"] == (26 if flag else 0), "Wrong memory or gallery")
            tests = data["tests"]
            require(set(tests) == ({"ru", "en", "visual"} if flag else {"ru", "en"}), "Missing serving phase")
            for name, trial in tests.items():
                samples = trial["ns"]
                require(len(samples) == (29 if name == "visual" else 20) and
                        trial["first_ms"] == samples[0] / 1e6 and
                        all(trial[k] == v for k, v in times(samples).items()), "Mismatched server latency")
            print(f'V{generation} {kind} · start {data["ready_seconds"]:.2f} s, peak {data["peak_bytes"]/2**30:.2f} GiB')
        doc = read(path / f"http-v{generation}.json")
        health = doc["health"]
        require(health["ranking"] == chosen and health["release_id"] == read(checkpoint)["release_id"]
                and health["documents"] == 581809 and health["movie_count"] == 42207
                and health["reference_movies"] == 26 and health["audio"], "Wrong HTTP profile")
        expected = [r for g in groups for r in read_rows(path / f"{prefix}-{g}-ranks.jsonl")]
        require(len(expected) == len(doc["real"]) == (90 if generation == 2 else 139), "Missed HTTP cases")
        for actual, ref in aligned(doc["real"], expected):
            require(actual["query_id"] == ref["query_id"] and actual["ids"] == ref["top10"][chosen][:3]
                    and actual["bm25"] == ref["top10"]["bm25"][:3], "Changed HTTP or baseline ranking")
        if generation == 3:
            for sample, key in aligned(doc["examples"], ["wiki:142327", "wiki:216072", "wiki:74830"]):
                require(sample["top3"][0] == key and sample["photos"] >= 1, "Saved live example differs")
        positive, negative = doc["clips"]
        require(positive["visual"]["verified"] and positive["results"] == ["wiki:57585"]
                and not negative["visual"]["verified"] and
                all(x["visual"]["frames"] == 12 for x in doc["clips"]), "Different sample verdict")
        print(f'V{generation} HTTP · {len(expected)} matching top threes including BM25, '
              f'{times([r["time_ns"] for r in doc["real"]])}')
    extension = read(path / "extension-replay.json")
    verify(extension)
    for group, stats in extension["results"].items():
        print(f'Extension replay · {group} · accepted {stats["accepted"]}/{stats["n"]}, wrong {stats["false"]}')
