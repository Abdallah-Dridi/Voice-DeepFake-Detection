"""One front end for the cache, inspection and fresh WAV inference."""

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "experiment.json").read_text())
ARCHIVE = ROOT / "data" / "release_in_the_wild.zip"
RESULT = ROOT / "results"
MODELS = ROOT / "models"
SR = C["sample_rate"]
FRAME = C["frame"]
BANDS = C["bands"]
SEG = C["segments"]
WINDOW = signal.windows.hann(FRAME, sym=False).astype("float32")
SOS = signal.butter(
    C["butter_order"], C["passband_hz"], fs=SR, btype="bandpass", output="sos"
)
FIR = signal.firwin(41, 0.5, window=("kaiser", C["kaiser_beta"]))


def codec_table():
    # Build every possible PCM16 -> PCMU byte -> linear float once.
    buf = io.BytesIO()
    pcm = np.arange(-32768, 32768, dtype=np.int16)
    sf.write(buf, pcm, C["phone_rate"], format="RAW", subtype="ULAW")
    assert len(buf.getvalue()) == 65536
    buf.seek(0)
    return sf.read(
        buf,
        format="RAW",
        subtype="ULAW",
        channels=1,
        samplerate=C["phone_rate"],
        dtype="float32",
    )[0]


ULAW = codec_table()


def phone(x):
    assert SR == 2 * C["phone_rate"]
    filtered = signal.sosfilt(SOS, x)
    narrow = signal.resample_poly(filtered, 1, 2, window=FIR, padtype="constant")
    indices = np.clip(np.rint(narrow * 32768), -32768, 32767).astype(np.int32) + 32768
    restored = signal.resample_poly(ULAW[indices], 2, 1, window=FIR, padtype="constant")
    return restored[: len(x)].astype("float32")


def read_audio(source):
    with sf.SoundFile(source) as wav:
        if wav.samplerate != SR or wav.channels != 1:
            raise ValueError("Expected mono 16 kHz WAV")
        x = wav.read(dtype="float32")
        if len(x) != wav.frames or len(x) < FRAME * SEG or not np.isfinite(x).all():
            raise ValueError("Incomplete, nonfinite or too short for eight frames")
        return x, wav.subtype


def frame_bands(x):
    frames = x[: len(x) // FRAME * FRAME].reshape(-1, FRAME)
    power = np.abs(fft.rfft(frames * WINDOW, axis=1)[:, 1:]) ** 2 / WINDOW.sum() ** 2
    pooled = power.reshape(len(frames), BANDS, -1).mean(axis=2)
    return 10 * np.log10(np.maximum(pooled, C["power_floor"]))


def features(x):
    bands = frame_bands(x)
    chunks = np.array_split(bands, SEG)
    return np.stack([np.r_[chunk.mean(0), chunk.std(0)] for chunk in chunks])


def archive_audio(z, filename):
    return read_audio(io.BytesIO(z.read("release_in_the_wild/" + filename)))[0]
