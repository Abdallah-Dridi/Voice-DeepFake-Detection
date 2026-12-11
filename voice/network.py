"""Small temporal CNN and pooled MLP with a shared explicit Adam implementation."""

import numpy as np
from scipy.special import expit

from .audio import C


def design(x, family, coverage):
    if coverage == "middle":
        x = x[:, 2:6]
    if family == "mlp":
        return x.mean(axis=1, keepdims=True)
    # Three adjacent segment descriptors flattened in temporal order.
    return np.concatenate([x[:, i : i + x.shape[1] - 2] for i in range(3)], axis=2)


class Net:
    def __init__(self, width, seed):
        rng = np.random.default_rng(seed)
        self.w = []
        dims = [width, *C["hidden"], 1]
        for a, b in zip(dims, dims[1:]):
            scale = np.sqrt(6 / (a + b))
            self.w.extend(
                [
                    rng.uniform(-scale, scale, (a, b)).astype("float32"),
                    np.zeros(b, "float32"),
                ]
            )
        self.m = [np.zeros_like(w) for w in self.w]
        self.v = [np.zeros_like(w) for w in self.w]
        self.step = 0

    def forward(self, x):
        w, b, v, c, u, d = self.w
        local = np.maximum(0, x @ w + b)
        pooled = local.mean(1)
        hidden = np.maximum(0, pooled @ v + c)
        score = expit((hidden @ u + d)[:, 0])
        return score, (local, pooled, hidden)

    def update(self, x, y):
        p, (local, pooled, hidden) = self.forward(x)
        delta = (p - y.astype("float32"))[:, None] / len(y)
        dh = (delta @ self.w[4].T) * (hidden > 0)
        dl = (dh @ self.w[2].T)[:, None, :] * (local > 0) / local.shape[1]
        grads = [
            x.reshape(-1, x.shape[-1]).T @ dl.reshape(-1, dl.shape[-1]),
            dl.sum((0, 1)),
            pooled.T @ dh,
            dh.sum(0),
            hidden.T @ delta,
            delta.sum(0),
        ]
        self.step += 1
        for i, g in enumerate(grads):
            if i % 2 == 0:
                g += C["alpha"] * self.w[i]
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mhat = self.m[i] / (1 - 0.9**self.step)
            vhat = self.v[i] / (1 - 0.999**self.step)
            self.w[i] -= C["learning_rate"] * mhat / (np.sqrt(vhat) + 1e-8)
        return p


def probability(net, x):
    return np.concatenate(
        [net.forward(x[i : i + 256])[0] for i in range(0, len(x), 256)]
    )


def normalize(x, mean, scale):
    return (x - mean) / scale
