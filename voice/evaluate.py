"""Score paired recordings only after all choices and model files are frozen."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits

from .audio import MODELS, RESULT, ROOT
from .experiment import CONDITIONS, digest, predict
from .feature_store import open_features


def metrics(g):
    tn, fp, fn, tp = confusion_matrix(g.y, g.decision, labels=[0, 1]).ravel()
    far = fp / (tn + fp) if tn + fp else np.nan
    miss = fn / (fn + tp) if fn + tp else np.nan
    return dict(
        n=len(g),
        spoofs=int(tp + fn),
        prevalence=g.y.mean(),
        AP=average_precision_score(g.y, g.score) if g.y.nunique() == 2 else np.nan,
        BA=1 - (far + miss) / 2,
        FAR=far,
        miss=miss,
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
    )


def summarize(p, keys):
    return pd.DataFrame(
        [
            {**dict(zip(keys, k)), **metrics(g)}
            for k, g in p.groupby(keys, observed=True)
        ]
    )


def contrasts(table, family, seed, extras):
    r = []
    for category, g in table.groupby(extras, observed=True):
        group = dict(
            zip(extras, category if isinstance(category, tuple) else (category,))
        )
        g = g.set_index(["model", "condition"])
        clean, mix = [f"{family}-{arm}-{seed}" for arm in ["original", "mixed"]]
        for title, a, b in [
            ("channel_original", (clean, "phone"), (clean, "original")),
            ("channel_mixed", (mix, "phone"), (mix, "original")),
            ("exposure_phone", (mix, "phone"), (clean, "phone")),
            ("exposure_original", (mix, "original"), (clean, "original")),
        ]:
            r.append(
                dict(
                    **group,
                    seed=seed,
                    contrast=title,
                    **{
                        k: g.loc[a, k] - g.loc[b, k]
                        for k in ["AP", "BA", "FAR", "miss"]
                    },
                )
            )
    return pd.DataFrame(r)


def score_partition(model_dir, freeze_path, splits):
    frozen = json.loads(freeze_path.read_text())
    assert digest(ROOT / "experiment.json") == frozen["config_hash"]
    assert digest(ROOT / "docs/protocol.md") == frozen["protocol_hash"]
    assert digest(RESULT / "manifest.csv") == frozen["split_id"]
    meta = pd.read_csv(RESULT / "manifest.csv")
    cache = open_features()
    held = meta[meta.split.isin(splits)]
    q = meta.loc[meta.split == "train", "seconds"].quantile([0.25, 0.5, 0.75]).tolist()
    parts = []
    for name, h in frozen["models"].items():
        path = model_dir / f"{name}.joblib"
        assert digest(path) == h
        bundle = joblib.load(path)
        for k, cond in enumerate(CONDITIONS):
            g = held[["file", "split", "speaker", "label", "seconds"]].copy()
            g["y"] = g.label.eq("spoof").astype(int)
            g["model"] = name
            g["condition"] = cond
            g["score"] = predict(bundle, cache[held.cache_row, k], held.seconds).astype(
                np.float64
            )
            g["threshold"] = bundle["threshold"]
            g["decision"] = (g.score >= g.threshold).astype(int)
            g["duration_quartile"] = np.searchsorted(q, g.seconds, side="left") + 1
            parts.append(g)
    p = pd.concat(parts, ignore_index=True)
    assert not p.duplicated(["file", "model", "condition"]).any()
    assert (
        p.groupby(["file", "model"]).condition.nunique().eq(2).all()
        and p.score.between(0, 1).all()
    )
    return p


def main(refit=False):
    run = ROOT / "runs/refit" if refit else RESULT
    model_dir = run / "models" if refit else MODELS
    freeze_path = run / "freeze.json"
    frozen = json.loads(freeze_path.read_text())
    output = ROOT / "runs" / ("refit-evaluation" if refit else "evaluation")
    output.mkdir(parents=True, exist_ok=True)
    p = score_partition(model_dir, freeze_path, ["validation", "test"])
    p.to_csv(output / "predictions.csv", index=False)
    # Read the saved, auditable score table as the single source for summaries.
    p = pd.read_csv(output / "predictions.csv")
    assert (p.decision == (p.score >= p.threshold)).all()
    keys = ["split", "model", "condition"]
    overall = summarize(p, keys)
    overall.to_csv(output / "metrics.csv", index=False)
    speakers = summarize(p, keys + ["speaker"])
    speakers.to_csv(output / "by_speaker.csv", index=False)
    summarize(p, keys + ["duration_quartile"]).to_csv(
        output / "by_duration.csv", index=False
    )
    test = p[p.split == "test"]
    loo = pd.concat(
        [
            summarize(test[test.speaker != s], keys).assign(omitted=s)
            for s in test.speaker.unique()
        ]
    )
    for name, table, extra in [
        ("paired", overall, ["split"]),
        ("speaker_deltas", speakers, ["split", "speaker"]),
        ("leave_one_out", loo, ["split", "omitted"]),
    ]:
        pd.concat(
            [contrasts(table, frozen["family"], s, extra) for s in [17, 43]]
        ).to_csv(output / f"{name}.csv", index=False)
    print(overall[overall.split == "test"].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Evaluate checkpoints from the training run",
    )
    with threadpool_limits(limits=1):
        main(parser.parse_args().refit)
