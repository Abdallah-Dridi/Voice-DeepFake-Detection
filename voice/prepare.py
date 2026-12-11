"""Decode in physical archive order; deterministic repair before any fitting."""

import hashlib
import io
import json
import time
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .audio import ARCHIVE, BANDS, ROOT, SEG, SR, C, features, phone, read_audio
from .feature_store import sha256

RESULT = ROOT / "runs" / "prepared"


def split_rows(meta):
    names = (
        meta.speaker.drop_duplicates()
        .sort_values()
        .sample(frac=1, random_state=C["split_seed"])
        .tolist()
    )
    base = dict(
        zip(names, ["train"] * 38 + ["validation"] * 8 + ["test"] * 8, strict=True)
    )
    meta["seeded_split"] = meta.speaker.map(base)
    adjusted = base.copy()
    for outgoing, incoming in [
        ("Bill Clinton", "2Pac"),
        ("Barack Obama", "Martin Luther King"),
    ]:
        adjusted[incoming], adjusted[outgoing] = base[outgoing], base[incoming]
    meta["split"] = meta.speaker.map(adjusted)


def shares(df, column):
    rows = []
    for (s, label), g in df.groupby([column, "label"]):
        counts = g.speaker.value_counts()
        rows.append(
            dict(
                split=s,
                label=label,
                n=len(g),
                speakers=g.speaker.nunique(),
                prevalence=len(g) / sum(df[column] == s),
                leader=counts.index[0],
                leader_clips=int(counts.iloc[0]),
                share=counts.iloc[0] / len(g),
            )
        )
    return pd.DataFrame(rows)


def main():
    start = time.monotonic()
    RESULT.mkdir(exist_ok=True, parents=True)
    with ZipFile(ARCHIVE) as z:
        meta = pd.read_csv(io.BytesIO(z.read("release_in_the_wild/meta.csv"))).apply(
            lambda c: c.str.strip()
        )
        assert (
            list(meta) == ["file", "speaker", "label"]
            and not meta.isna().any().any()
            and not meta.eq("").any().any()
        )
        assert set(meta.label) == {"bona-fide", "spoof"} and meta.file.is_unique
        members = [i for i in z.infolist() if i.filename.lower().endswith(".wav")]
        names = [PurePosixPath(i.filename).name for i in members]
        assert len(set(names)) == len(names) == len(meta) and set(names) == set(
            meta.file
        )
        split_rows(meta)
        indices = dict(zip(meta.file, meta.index))
        cache = np.lib.format.open_memmap(
            RESULT / "features.partial.npy",
            mode="w+",
            dtype="float32",
            shape=(len(meta), 2, SEG, BANDS * 2),
        )
        records = []
        for i, (name, member) in enumerate(zip(names, members)):
            x, subtype = read_audio(io.BytesIO(z.read(member)))
            assert subtype in {"FLOAT", "PCM_16", "PCM_24"}, (
                "Need lossless canonical decode"
            )
            canonical = x.astype("<f4", copy=True)
            canonical[canonical == 0] = 0
            records.append(
                (name, len(x), subtype, hashlib.sha256(canonical.tobytes()).hexdigest())
            )
            cache[indices[name]] = [features(x), features(phone(x))]
            if i % 4000 == 0:
                print(i, round(time.monotonic() - start, 1), flush=True)
        cache.flush()
        del cache
    info = pd.DataFrame(records, columns=["file", "samples", "subtype", "pcm_sha256"])
    meta = meta.merge(info, validate="one_to_one", sort=False)
    meta["seconds"] = meta.samples / SR
    meta["cache_row"] = meta.index
    meta["included"] = True
    meta["reason"] = ""
    for _, g in meta[meta.pcm_sha256.duplicated(keep=False)].groupby("pcm_sha256"):
        conflict = g.label.nunique() > 1 or g.speaker.nunique() > 1
        drop = g.index if conflict else g.sort_values("cache_row").index[1:]
        meta.loc[drop, ["included", "reason"]] = [
            False,
            "ambiguous label/speaker" if conflict else "redundant exact copy",
        ]
    kept = meta[meta.included]
    assert (
        kept.pcm_sha256.is_unique and kept.groupby("speaker").split.nunique().max() == 1
    )
    for name, rows, col in [
        ("seeded", meta, "seeded_split"),
        ("swapped", meta, "split"),
        ("final", kept, "split"),
    ]:
        shares(rows, col).to_csv(RESULT / f"shares_{name}.csv", index=False)
    kept.groupby(["split", "speaker", "label"]).size().unstack(fill_value=0).to_csv(
        RESULT / "speakers.csv"
    )
    meta.to_csv(RESULT / "audit.csv", index=False)
    kept.to_csv(RESULT / "manifest.csv", index=False)
    (RESULT / "features.partial.npy").replace(RESULT / "features.npy")
    report = dict(
        clips=len(meta),
        labels=meta.label.value_counts().to_dict(),
        speakers=meta.speaker.nunique(),
        subtypes=meta.subtype.value_counts().to_dict(),
        seconds=meta.seconds.describe().to_dict(),
        cross_split_hash_groups=int(
            (meta.groupby("pcm_sha256").split.nunique() > 1).sum()
        ),
        excluded=int((~meta.included).sum()),
        elapsed_seconds=time.monotonic() - start,
        split_id=hashlib.sha256((RESULT / "manifest.csv").read_bytes()).hexdigest(),
    )
    (RESULT / "audit.json").write_text(json.dumps(report, indent=2))
    release = json.loads((ROOT / "data/features/index.json").read_text())
    if (
        report["split_id"] != release["manifest_sha256"]
        or sha256(RESULT / "features.npy") != release["array_sha256"]
    ):
        raise ValueError(
            "Rebuilt manifest or features differ from the published release"
        )
    print(report, flush=True)


if __name__ == "__main__":
    main()
