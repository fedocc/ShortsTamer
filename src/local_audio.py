"""Decode short local media samples in memory, without passing a filename to Whisper."""
from io import BytesIO

SAMPLE_RATE = 16000
MAX_SECONDS = 12


def samples(data):
    import av
    import numpy as np
    if data.startswith(b'RIFF') and data[8:12] == b'WAVE':
        fmt = 'wav'
    elif data.startswith(bytes.fromhex("1a45dfa3")):
        fmt = 'matroska,webm'
    else:
        raise ValueError("Expected WebM/Opus or WAV")
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    output = []
    count = 0
    with av.open(BytesIO(data), mode='r', format=fmt, options={'protocol_whitelist':'pipe'}) as container:
        if not container.streams.audio:
            raise ValueError("Audio track required")
        for frame in container.decode(audio=0):
            if frame.sample_rate > 192_000 or len(frame.layout.channels) > 8:
                raise ValueError("Unsupported channel count or rate")
            for part in resampler.resample(frame):
                count += part.samples
                if count > MAX_SECONDS * SAMPLE_RATE:
                    raise ValueError("Audio sample too long")
                output.append(part.to_ndarray().reshape(-1))
        output.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not output:
        raise ValueError("Empty audio")
    wave = np.concatenate(output)
    if len(wave) > MAX_SECONDS * SAMPLE_RATE or not np.isfinite(wave).all():
        raise ValueError("Malformed audio")
    return wave


def transcribe(model, data):
    import numpy as np
    wave = samples(data)
    if len(wave) < SAMPLE_RATE * .25 or np.max(np.abs(wave)) < .001:
        return {"text": "", "language": None}
    segments, info = model.transcribe(wave, beam_size=3, vad_filter=True,
        vad_parameters={"min_silence_duration_ms":450}, condition_on_previous_text=False)
    return {"text":" ".join(part.text.strip() for part in segments if part.text.strip()).strip(),
            "language":info.language, "duration":round(len(wave) / SAMPLE_RATE, 2)}
