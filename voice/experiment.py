"""One reproducible development run; evaluation is a separate command."""

import copy
import hashlib
import json
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .audio import RESULT, ROOT, C
from .feature_store import open_features
from .network import Net, design, normalize, probability

CONDITIONS = ["original", "phone"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def threshold(y, p):
    fpr, tpr, t = roc_curve(y, p, drop_intermediate=False)
    finite = np.isfinite(t)
    j = (tpr - fpr)[finite]
    return float(t[finite][np.isclose(j, j.max(), rtol=0, atol=1e-12)].max())


def choose_reference_features(x, seconds, family):
    if family == "duration":
        return np.log(np.asarray(seconds))[:, None]
    return x.mean(axis=1)


def predict(bundle, x, seconds):
    family = bundle["family"]
    if family in {"duration", "logistic"}:
        a = choose_reference_features(x, seconds, family)
        return bundle["classifier"].predict_proba(a)[:, 1]
    a = normalize(x, bundle["mean"], bundle["scale"])
    return probability(bundle["net"], design(a, family, bundle["coverage"]))


def learn(cache, train, val, family, coverage, seed, mixed, epochs, tag):
    start = time.monotonic()
    tx = train.cache_row.to_numpy()
    y = train.label.eq("spoof").to_numpy()
    vy = val.label.eq("spoof").to_numpy()
    # Fit on original training segments only; use identical scales in both arms.
    originals = cache[tx, 0]
    mean = originals.mean((0, 1), dtype=np.float64).astype("float32")
    scale = np.maximum(originals.std((0, 1), dtype=np.float64), 1e-4).astype("float32")
    del originals
    vx = [
        design(normalize(cache[val.cache_row, k], mean, scale), family, coverage)
        for k in range(2)
    ]
    net = Net(vx[0].shape[-1], seed)
    ordering = np.random.default_rng(seed)
    exposure = np.random.default_rng(seed + 1000)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        order = ordering.permutation(len(tx))
        picks = (
            exposure.random(len(tx)) < (C["phone_probability"] if mixed else 0)
        ).astype(int)
        losses = []
        for i in range(0, len(tx), C["batch"]):
            batch = order[i : i + C["batch"]]
            x = normalize(cache[tx[batch], picks[batch]], mean, scale)
            p = net.update(design(x, family, coverage), y[batch])
            q = np.clip(p.astype(float), 1e-12, 1 - 1e-12)
            losses.extend(-np.where(y[batch], np.log(q), np.log1p(-q)))
        ps = [probability(net, x) for x in vx]
        aps = [average_precision_score(vy, p) for p in ps]
        history.append(
            dict(
                run=tag,
                epoch=epoch,
                train_bce=np.mean(losses),
                val_bce_original=log_loss(vy, ps[0]),
                val_bce_phone=log_loss(vy, ps[1]),
                ap_original=aps[0],
                ap_phone=aps[1],
                mean_ap=np.mean(aps),
                phone_clips=int(picks.sum()),
            )
        )
        if np.mean(aps) > best:
            best = np.mean(aps)
            bundle = dict(
                family=family,
                coverage=coverage,
                seed=seed,
                net=copy.deepcopy(net),
                mean=mean,
                scale=scale,
                epoch=epoch,
                threshold=threshold(vy, ps[0]),
            )
    info = dict(
        run=tag,
        family=family,
        coverage=coverage,
        seed=seed,
        mixed=mixed,
        clips=len(train),
        epochs=epochs,
        selected_epoch=bundle["epoch"],
        seconds=time.monotonic() - start,
        **{
            k: history[bundle["epoch"] - 1][k]
            for k in ["ap_original", "ap_phone", "mean_ap"]
        },
    )
    print(f"{tag}: epoch {bundle['epoch']}, mean validation AP {best:.4f}", flush=True)
    return bundle, info, history


def checks(cache, train, output):
    rows = pd.concat([g.sample(8, random_state=17) for _, g in train.groupby("label")])
    x = cache[rows.cache_row, 0]
    y = rows.label.eq("spoof").to_numpy()
    x = normalize(x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 1e-4))
    tests = []
    for family in ["mlp", "cnn"]:
        a = design(x, family, "full")
        net = Net(a.shape[-1], 17)
        p0 = probability(net, a)
        assert p0.shape == (16,) and np.isfinite(p0).all()
        for _ in range(300):
            net.update(a, y)
        p = probability(net, a)
        row = dict(
            family=family,
            examples=len(y),
            steps=300,
            initial_loss=log_loss(y, p0),
            final_loss=log_loss(y, p),
            accuracy=np.mean((p >= 0.5) == y),
        )
        assert row["final_loss"] < row["initial_loss"] / 2 and row["accuracy"] >= 0.9
        tests.append(row)
    pd.DataFrame(tests).to_csv(output / "learning_checks.csv", index=False)


def save_model(tag, bundle, model_dir):
    bundle.update(config=C, model=tag)
    path = model_dir / f"{tag}.joblib"
    joblib.dump(bundle, path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    return digest(path)


def main():
    output = ROOT / "runs" / "refit"
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(RESULT / "manifest.csv")
    train = meta[meta.split == "train"]
    val = meta[meta.split == "validation"]
    cache = open_features()
    checks(cache, train, output)
    history, runs, hashes = [], [], {}
    pilot = train.sample(C["pilot_clips"], random_state=C["seeds"][0])
    for family in ["mlp", "cnn"]:
        for coverage in ["full", "middle"]:
            _, info, h = learn(
                cache,
                pilot,
                val,
                family,
                coverage,
                17,
                False,
                C["pilot_epochs"],
                f"pilot-{family}-{coverage}",
            )
            runs.append(info)
            history.extend(h)
    best = max(r["mean_ap"] for r in runs)
    family, coverage = next(
        (r["family"], r["coverage"])
        for r in sorted(
            runs, key=lambda r: (r["coverage"] != "full", r["family"] != "mlp")
        )
        if r["mean_ap"] >= best - 0.005
    )
    for ref in ["duration", "logistic"]:
        start = time.monotonic()
        model = (
            make_pipeline(
                SplineTransformer(
                    n_knots=5, degree=3, knots="quantile", include_bias=False
                ),
                LogisticRegression(max_iter=500),
            )
            if ref == "duration"
            else make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        )
        model.fit(
            choose_reference_features(cache[train.cache_row, 0], train.seconds, ref),
            train.label.eq("spoof"),
        )
        bundle = dict(family=ref, classifier=model)
        ps = [predict(bundle, cache[val.cache_row, k], val.seconds) for k in range(2)]
        truth = val.label.eq("spoof")
        bundle["threshold"] = threshold(truth, ps[0])
        hashes[ref] = save_model(ref, bundle, model_dir)
        aps = [average_precision_score(truth, p) for p in ps]
        runs.append(
            dict(
                run=ref,
                family=ref,
                clips=len(train),
                seconds=time.monotonic() - start,
                ap_original=aps[0],
                ap_phone=aps[1],
                mean_ap=np.mean(aps),
            )
        )
    for seed in C["seeds"]:
        for mixed in [False, True]:
            tag = f"{family}-{'mixed' if mixed else 'original'}-{seed}"
            bundle, info, h = learn(
                cache, train, val, family, coverage, seed, mixed, C["epochs"], tag
            )
            hashes[tag] = save_model(tag, bundle, model_dir)
            runs.append(info)
            history.extend(h)
    pd.DataFrame(runs).to_csv(output / "runs.csv", index=False)
    pd.DataFrame(history).to_csv(output / "learning_curves.csv", index=False)
    freeze = dict(
        family=family,
        coverage=coverage,
        primary_seed=C["seeds"][0],
        models=hashes,
        split_id=digest(RESULT / "manifest.csv"),
        config_hash=digest(ROOT / "experiment.json"),
        protocol_hash=digest(ROOT / "docs/protocol.md"),
        python=sys.version,
        platform=platform.platform(),
    )
    (output / "freeze.json").write_text(json.dumps(freeze, indent=2))
    return pd.DataFrame(runs)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
