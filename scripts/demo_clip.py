"""Two local, bounded test excerpts for the browser. Never give the file name to the ranker."""
from fractions import Fraction
from io import BytesIO
import wave

from .save_defense import read
from .trailer_media import RATE, SECONDS, SHA256, SOURCES, open_file, paths, sample_audio, verify_movie

# A positive control and an outside-catalog control from the published evaluation, both PD on Commons.
# These buttons illustrate a known result, so their runs never count as additional test observations.
EXAMPLES = {"a": (37357685, True), "b": (43760855, False)}
FPS = 12


def example_files():
    records = {r["file_id"]: r for r in read(SOURCES)}
    hashes = read(SHA256)
    for name, (identifier, covered) in EXAMPLES.items():
        row = records[identifier]
        if row["covered"] is not covered or row["license_label"] != "Public domain":
            raise ValueError("Unexpected demo source")
        video, _ = paths(row)
        if video.is_file():
            verify_movie(video, row, hashes[str(identifier)])
            yield name, video, row["start_ms"] / 1000


def encode_window(path, start):
    """Transcode the measured 12 s window to WebM without source titles, metadata or captions."""
    import av
    import numpy as np

    wav, samples = sample_audio(path, start)
    if samples != RATE * SECONDS:
        raise ValueError("Incomplete audio in local example")
    with wave.open(BytesIO(wav), "rb") as audio:
        pcm = np.frombuffer(audio.readframes(samples), dtype="<i2").reshape(1, -1)

    data = BytesIO()
    with open_file(path, start, True) as source, av.open(data, "w", format="webm") as out:
        original = source.streams.video[0]
        video = out.add_stream("libvpx", rate=FPS, options={"deadline": "realtime", "cpu-used": "6"})
        video.width = min(640, original.width // 2 * 2)
        video.height = round(original.height * video.width / original.width / 2) * 2
        video.pix_fmt = "yuv420p"
        video.bit_rate = 750000
        video.thread_count = 2
        voice = out.add_stream("libopus", rate=RATE)
        voice.layout = "mono"
        voice.bit_rate = 32000
        frame_index = cursor = 0
        for frame in source.decode(video=0):
            if frame.pts is None or frame.time < start + frame_index / FPS:
                continue
            if frame.time - (start + frame_index / FPS) > .25:
                raise ValueError("Missing video in local example")
            raw = frame.reformat(width=video.width, height=video.height, format=video.pix_fmt)
            raw.pts, raw.time_base = frame_index, Fraction(1, FPS)
            out.mux(video.encode(raw))
            frame_index += 1
            while cursor < min(samples, frame_index * RATE // FPS):
                piece = av.AudioFrame.from_ndarray(pcm[:, cursor:cursor+320], format="s16", layout="mono")
                piece.pts, piece.time_base, piece.sample_rate = cursor, Fraction(1, RATE), RATE
                out.mux(voice.encode(piece))
                cursor += piece.samples
            if frame_index == FPS * SECONDS:
                break
        if frame_index != FPS * SECONDS or cursor != samples:
            raise ValueError("Incomplete local example")
        out.mux(video.encode(None))
        out.mux(voice.encode(None))
    return data.getvalue()


def prepare():
    """Preview is optional. A missing codec must not disable live search."""
    try:
        return {key: encode_window(video, start) for key, video, start in example_files()}
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"Video examples unavailable ({type(error).__name__})", flush=True)
        return {}
