"""Optional rebuild of the two sets of audio features from the original ZIP."""

from hashlib import sha256
from itertools import permutations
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


def read_audio(source):
    audio, rate = sf.read(source, dtype="float32")
    if not np.isfinite(audio).all() or rate != 16000 or audio.ndim != 1 or len(audio) < 2048:
        raise ValueError("Expected mono 16 kHz audio with at least 2048 samples")
    return audio


def speaker_split(clips):
    """Recreate the original shuffle and the two speaker exchanges."""
    names = clips.speaker.drop_duplicates().sort_values().sample(frac=1, random_state=42)
    groups = ["train"] * 38 + ["validation"] * 8 + ["test"] * 8
    initial = dict(zip(names, groups, strict=True))
    start = clips.speaker.map(initial)
    counts = clips.groupby([start.rename("group"), "speaker", "label"]).size().unstack()
    train = counts.loc["train"]

    # For each possible replacement, find the largest share of either class.
    def options(group, outgoing):
        others = counts.loc[group].drop(outgoing)
        scores = {}
        for name in train.index:
            updated = pd.concat([others, train.loc[[name]]])
            scores[name] = (updated.max() / updated.sum()).max()
        return scores

    val = options("validation", "Bill Clinton")
    test = options("test", "Barack Obama")
    pairs = permutations(train.index, 2)
    a, b = min(pairs, key=lambda pair: max(val[pair[0]], test[pair[1]]))
    final = initial.copy()
    final["Bill Clinton"], final[a] = "train", "validation"
    final["Barack Obama"], final[b] = "train", "test"
    return start, clips.speaker.map(final)


def read_metadata(archive):
    raw = archive.read("release_in_the_wild/meta.csv")
    clips = pd.read_csv(BytesIO(raw)).apply(lambda col: col.str.strip())
    members = [name for name in archive.namelist() if name.lower().endswith(".wav")]
    names = [Path(name).name for name in members]
    if clips.isna().any().any() or clips.eq("").any().any():
        raise ValueError("Missing metadata")
    if not clips.file.is_unique or sorted(names) != sorted(clips.file):
        raise ValueError("Expected one WAV per metadata row")
    if set(clips.label) != {"bona-fide", "spoof"} or not clips.groupby("speaker").label.nunique().eq(2).all():
        raise ValueError("Check speaker labels")
    return clips, members


def rebuild():
    # Keep the original row order even when the ZIP stores files in another order.
    with ZipFile("release_in_the_wild.zip") as archive:
        clips, members = read_metadata(archive)
        _, clips["split"] = speaker_split(clips)
        rows = dict(zip(clips.file, clips.index))
        durations = np.zeros(len(clips))
        features = np.empty((len(clips), 2, 8, 64), dtype="float32")
        seen = set()
        for number, member in enumerate(members, 1):
            i = rows[Path(member).name]
            audio = read_audio(BytesIO(archive.read(member)))
            audio[audio == 0] = 0  # Treat positive and negative zero alike.
            digest = sha256(audio.astype("<f4", copy=False).tobytes()).digest()
            if digest in seen:
                raise ValueError(f"Duplicate recording at {member}")
            seen.add(digest)
            durations[i] = len(audio) / 16000
            features[i] = [extract_features(audio), extract_features(simulate_phone(audio))]
            if number % 4000 == 0:
                print(number, "recordings processed", flush=True)

    clips.insert(3, "seconds", durations)
    output = Path("rebuilt")
    (output / "features").mkdir(parents=True, exist_ok=True)
    clips.to_csv(output / "clips.csv", index=False)
    for start in range(0, len(clips), 4000):
        part = features[start:start + 4000]
        np.savez_compressed(output / "features" / f"{start:05d}.npz", features=part)
    print(len(seen), "unique recordings saved in rebuilt/")


if __name__ == "__main__":
    rebuild()
