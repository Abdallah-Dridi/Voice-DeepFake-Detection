"""Restore the published feature matrix in its original manifest order."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .audio import RESULT, ROOT


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_features():
    directory = ROOT / "data" / "features"
    index = json.loads((directory / "index.json").read_text())
    if sha256(RESULT / "manifest.csv") != index["manifest_sha256"]:
        raise ValueError("The clip manifest differs from the feature release")
    if sha256(ROOT / "experiment.json") != index["config_sha256"]:
        raise ValueError("The configuration differs from the feature release")
    target = ROOT / "runs" / "cache" / "features.npy"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and sha256(target) == index["array_sha256"]:
        return np.load(target, mmap_mode="r")
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        matrix = np.lib.format.open_memmap(
            pending, mode="w+", dtype="float32", shape=tuple(index["shape"])
        )
        offset = 0
        for part in index["parts"]:
            source = directory / part["name"]
            if sha256(source) != part["sha256"]:
                raise ValueError(f"Feature checksum mismatch in {source.name}")
            with np.load(source, allow_pickle=False) as archive:
                block = archive["features"]
            matrix[offset : offset + len(block)] = block
            offset += len(block)
        matrix.flush()
        del matrix
        if offset != index["shape"][0] or sha256(pending) != index["array_sha256"]:
            raise ValueError(
                "The restored array differs from the published feature cache"
            )
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return np.load(target, mmap_mode="r")


if __name__ == "__main__":
    print("Paired feature matrix:", open_features().shape)
