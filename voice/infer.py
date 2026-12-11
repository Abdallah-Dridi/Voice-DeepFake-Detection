"""Score a mono 16 kHz WAV with a frozen checkpoint."""

import argparse
import json

import joblib

from .audio import MODELS, RESULT, SR, C, features, phone, read_audio
from .experiment import digest, predict


def score_wav(path, condition="original", model=None):
    f = json.loads((RESULT / "freeze.json").read_text())
    model = model or f"{f['family']}-mixed-{f['primary_seed']}"
    checkpoint = MODELS / f"{model}.joblib"
    if digest(checkpoint) != f["models"][model]:
        raise ValueError("Checkpoint hash differs from frozen record")
    b = joblib.load(checkpoint)
    if b["config"] != C:
        raise ValueError(
            "Front end configuration differs from saved training configuration"
        )
    x, _ = read_audio(path)
    if condition == "phone":
        x = phone(x)
    p = float(predict(b, features(x)[None], [len(x) / SR])[0])
    return dict(
        model=model,
        condition=condition,
        score=p,
        threshold=b["threshold"],
        label="spoof" if p >= b["threshold"] else "bona-fide",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument(
        "--condition", choices=["original", "phone"], default="original"
    )
    parser.add_argument("--model")
    args = parser.parse_args()
    print(json.dumps(score_wav(args.wav, args.condition, args.model), indent=2))
