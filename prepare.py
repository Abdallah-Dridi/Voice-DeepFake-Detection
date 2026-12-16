"""Optional rebuild of the two sets of audio features from the original ZIP."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import fft, signal


def simulate_phone(audio):
    # Limit the frequencies and reduce the sample rate from 16 to 8 kHz.
    band = signal.butter(4, [300, 3400], fs=16000, btype="bandpass", output="sos")
    filtered = signal.sosfilt(band, audio)
    window = signal.firwin(41, 0.5, window=("kaiser", 5))
    narrow = signal.resample_poly(filtered, 1, 2, window=window)

    # Encode and decode with the G.711 mu-law phone codec.
    pcm = np.clip(np.rint(narrow * 32768), -32768, 32767).astype("int16")
    buffer = BytesIO()
    sf.write(buffer, pcm, 8000, format="RAW", subtype="ULAW")
    buffer.seek(0)
    decoded, _ = sf.read(buffer, samplerate=8000, channels=1, format="RAW",
                         subtype="ULAW", dtype="float32")
    return signal.resample_poly(decoded, 2, 1, window=window)[:len(audio)].astype("float32")


def extract_features(audio):
    # Split the audio into short frames, dropping the incomplete last frame.
    frames = audio[:len(audio) // 256 * 256].reshape(-1, 256)
    window = signal.windows.hann(256, sym=False).astype("float32")
    spectrum = fft.rfft(frames * window, axis=1)[:, 1:]
    power = np.abs(spectrum) ** 2 / window.sum() ** 2

    # Group 128 frequencies into 32 bands and convert power to decibels.
    bands = power.reshape(len(frames), 32, 4).mean(axis=2)
    db = 10 * np.log10(np.maximum(bands, 1e-10))
    parts = np.array_split(db, 8)
    return np.stack([np.concatenate([part.mean(0), part.std(0)]) for part in parts])


def audio_pair(source):
    audio, rate = sf.read(source, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or len(audio) < 2048:
        raise ValueError("Expected mono 16 kHz audio with at least 2048 samples")
    return np.stack([extract_features(audio), extract_features(simulate_phone(audio))])


if __name__ == "__main__":
    files = pd.read_csv("data/clips.csv").file
    output = Path("data/features")
    output.mkdir(exist_ok=True)
    with ZipFile("release_in_the_wild.zip") as archive:
        for start in range(0, len(files), 4000):
            batch = []
            for name in files[start:start + 4000]:
                wav = archive.read("release_in_the_wild/" + name)
                batch.append(audio_pair(BytesIO(wav)))
            path = output / f"{start:05d}.npz"
            np.savez_compressed(path, features=np.stack(batch))
            print("Saved", path)
