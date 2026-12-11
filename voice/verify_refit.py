"""Compare the independent refit with every published clip score and decision."""

import numpy as np
import pandas as pd

from .audio import RESULT, ROOT


def main():
    key = ["split", "file", "speaker", "model", "condition"]

    def indexed(path):
        frame = pd.read_csv(path).set_index(key).sort_index()
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate clip scores in {path.name}")
        return frame

    original = indexed(RESULT / "predictions.csv")
    replay = indexed(ROOT / "runs/refit-evaluation/predictions.csv")
    pd.testing.assert_index_equal(replay.index, original.index)
    np.testing.assert_array_equal(replay.y, original.y)
    np.testing.assert_array_equal(replay.decision, original.decision)
    for column in ["score", "threshold"]:
        np.testing.assert_allclose(
            replay[column], original[column], rtol=1e-5, atol=2e-6
        )
    delta = (replay.score - original.score).abs().max()
    print(
        f"Matched {len(replay):,} decisions. Maximum absolute score difference: {delta:.3g}"
    )


if __name__ == "__main__":
    main()
