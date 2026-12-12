"""Verified local trailer windows. Never pass a source URL or video metadata to a model."""
import hashlib
from html import unescape
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
import wave

from .defense_data import ROOT

SOURCES = Path("data/evaluation/commons-trailers.json")
SHA256 = SOURCES.with_name("commons-sha256.json")
DIRECTORY = ROOT / "commons"
SECONDS, RATE = 12, 16000
HEADERS = {"User-Agent": "ShortsTamer/0.8 (academic search experiments; github.com/fedocc/ShortsTamer)"}
CLOCK = r"(\d+):(\d+):(\d+)[,.](\d{1,3})"
INTERVAL = re.compile(CLOCK + r"\s*-->\s*" + CLOCK)


def paths(row, root=DIRECTORY):
    link = urlparse(row["url"])
    ext = Path(link.path).suffix.lower()
    if (link.scheme != "https" or link.netloc != "upload.wikimedia.org"
            or not link.path.startswith("/wikipedia/commons/") or ext not in (".ogv", ".webm")):
        raise ValueError("Unexpected Commons path")
    return root / (str(int(row["file_id"])) + ext), root / (str(int(row["caption_revision"])) + ".srt")


def fetch(url, dest, limit):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=200) as response, dest.open("wb") as file:
                total = 0
                while data := response.read(1024 * 1024):
                    total += len(data)
                    if total > limit:
                        raise ValueError("Unexpected response size")
                    file.write(data)
            return
        except HTTPError as exc:
            if attempt == 3 or exc.code not in (429, 500, 502, 503, 504):
                raise
            delay = exc.headers.get("Retry-After", "")
            wait = int(delay) if delay.isdecimal() else 300 * (attempt + 1)
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            wait = 20 * (attempt+1)
        print(f"Waiting {wait} s before retrying Wikimedia", flush=True)
        time.sleep(wait)


def check_caption(data, row):
    if hashlib.sha256(data).hexdigest() != row["caption_sha256"]:
        raise ValueError(f"Changed subtitle revision {row['caption_revision']}")


def verify_movie(path, row, digest):
    h1, h2 = hashlib.sha1(), hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            h1.update(block)
            h2.update(block)
    if path.stat().st_size != row["bytes"] or h1.hexdigest() != row["sha1"] or h2.hexdigest() != digest:
        raise ValueError(f"Changed trailer {row['file_id']}")


def obtain(rows, root=DIRECTORY):
    """Fetch missing originals sequentially. Abort if any input differs, never silently change the cohort."""
    hashes = json.loads(SHA256.read_text("utf-8"))
    if set(hashes) != {str(r["file_id"]) for r in rows} or len(hashes) != len(rows):
        raise ValueError("Pinned video hashes do not match the manifest")
    root.mkdir(exist_ok=True, parents=True)
    by_revision = {r["caption_revision"]: r for r in rows}
    downloaded = False
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "download"
        if any(not paths(r, root)[1].exists() for r in rows):
            params = dict(action="query", format="json", formatversion=2, prop="revisions", rvprop="ids|content",
                          rvslots="main", revids="|".join(map(str, sorted(by_revision))))
            fetch("https://commons.wikimedia.org/w/api.php?" + urlencode(params), target, 8_000_000)
            for page in json.loads(target.read_bytes())["query"]["pages"]:
                for rev in page["revisions"]:
                    row = by_revision[rev["revid"]]
                    path = paths(row, root)[1]
                    data = rev["slots"]["main"]["content"].encode("utf-8")
                    check_caption(data, row)
                    if not path.exists():
                        sub = Path(tmp) / "captions"
                        sub.write_bytes(data)
                        sub.replace(path)
        for row in sorted(rows, key=lambda x: x["bytes"]):
            movie, sub = paths(row, root)
            check_caption(sub.read_bytes(), row)
            sha = hashes[str(row["file_id"])]
            if movie.exists():
                verify_movie(movie, row, sha)
            else:
                if downloaded:
                    time.sleep(50)
                print("Downloading verified original", movie, flush=True)
                fetch(row["url"], target, row["bytes"])
                verify_movie(target, row, sha)
                target.replace(movie)
                downloaded = True


def millis(groups):
    h, m, s, ms = groups
    return ((int(h)*60+int(m))*60+int(s))*1000+int(ms.ljust(3, "0"))


def captions(data, start, end):
    lines = data.decode("utf-8-sig").splitlines()
    out, visible = [], False
    for i, line in enumerate(lines):
        span = INTERVAL.search(line)
        if span:
            a, b = millis(span.groups()[:4]), millis(span.groups()[4:])
            if b <= a:
                raise ValueError("Invalid subtitle interval")
            visible = b > start and a < end
        elif "-->" in line:
            raise ValueError("Unreadable subtitle interval")
        elif not line.strip():
            visible = False
        elif visible:
            if line.strip().isdigit() and i+1 < len(lines) and INTERVAL.search(lines[i+1]):
                continue
            out.append(unescape(re.sub(r"<[^>]*>|\{\\[^}]*\}", " ", line)))
    return " ".join(" ".join(out).split())


def open_file(path, start, seek):
    import av
    container = av.open(str(path), mode="r", options={"protocol_whitelist": "file"})
    # On the pinned arm64 decoder, VP8 auto-threading produced different right-edge
    # pixels on repeated reads of the same PTS. Pin before seeking or decoding so
    # reference frames, demo footage, controls and queries use identical pixels.
    for stream in container.streams.video:
        if stream.codec_context.name == "vp8":
            stream.codec_context.thread_count = 1
    if seek and start > 3:
        try:
            container.seek(round((start-3) * av.time_base), backward=True)
        except av.error.FFmpegError:
            container.close()
            return open_file(path, start, False)
    return container


def jpeg(frame):
    from PIL import Image
    image = frame.to_image()
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def sample_frames(path, start, *, seek=True):
    frames, offsets = [], []
    with open_file(path, start, seek) as source:
        # Some Theora streams use empty packets to repeat the previous image. Do not feed
        # those packets to the decoder as flush commands. Keep the actual end-of-stream flush.
        packets = (p for p in source.demux(video=0) if p.size or p.pts is None)
        for frame in (f for packet in packets for f in packet.decode()):
            if frame.pts is None:
                continue
            stamp = float(frame.pts * frame.time_base)
            target = start + len(frames) + .5
            if stamp >= target:
                if stamp - target >= .5:
                    break
                frames.append(jpeg(frame))
                offsets.append(round((stamp-target)*1000, 3))
                if len(frames) == SECONDS:
                    return frames, offsets
    if seek:
        return sample_frames(path, start, seek=False)
    raise ValueError(f"Missing video samples: {path.name}")


def sample_audio(path, start, *, seek=True):
    import av
    import numpy as np
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    pcm = np.zeros(SECONDS * RATE, dtype="<i2")
    occupied = np.zeros(len(pcm), dtype=bool)
    cursor = None

    def store(chunk):
        nonlocal cursor
        if chunk.pts is None:
            raise ValueError("Missing PCM timestamps")
        offset = round(float(chunk.pts * chunk.time_base) * RATE) - round(start * RATE)
        # Millisecond WebM timestamps jitter with Vorbis packet lengths. Keep contiguous PCM
        # sample-accurate, while respecting genuine gaps or discontinuities above 30 ms.
        if cursor is not None and abs(offset - cursor) <= RATE * .03:
            offset = cursor
        cursor = offset + chunk.samples
        a, b = max(0, offset), min(len(pcm), offset + chunk.samples)
        if b > a:
            pcm[a:b] = chunk.to_ndarray().reshape(-1)[a-offset:b-offset]
            occupied[a:b] = True

    with open_file(path, start, seek) as source:
        if source.streams.audio:
            for frame in source.decode(audio=0):
                for part in resampler.resample(frame):
                    store(part)
                if frame.pts is not None and float(frame.pts * frame.time_base) > start + SECONDS + .1:
                    break
            for part in resampler.resample(None):
                store(part)
    if seek and occupied.mean() < .99:
        return sample_audio(path, start, seek=False)
    data = BytesIO()
    with wave.open(data, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())
    return data.getvalue(), int(occupied.sum())


def window(row, root=DIRECTORY):
    movie, sub = paths(row, root)
    start = row["start_ms"]
    text = captions(sub.read_bytes(), start, start + 1000*SECONDS)
    frames, offsets = sample_frames(movie, start / 1000)
    audio, samples = sample_audio(movie, start / 1000)
    return text, audio, frames, dict(frame_delays_ms=offsets, audio_samples=samples)
