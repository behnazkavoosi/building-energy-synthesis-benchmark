"""Fidelity metrics between real and synthetic windows of shape (N, T, 1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

def flatten_windows(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


def kl_divergence_bidirectional(real, fake, num_bins: int = 100, eps: float = 1e-12) -> dict:
    """KL in both directions between histograms of all values (shared bins)."""
    r, f = real.reshape(-1), fake.reshape(-1)
    bins = np.linspace(min(r.min(), f.min()), max(r.max(), f.max()), num_bins + 1)

    p, _ = np.histogram(r, bins=bins, density=True)
    q, _ = np.histogram(f, bins=bins, density=True)
    p, q = p + eps, q + eps
    p, q = p / p.sum(), q / q.sum()

    return {
        "kl_real_fake": float(np.sum(p * np.log(p / q))),
        "kl_fake_real": float(np.sum(q * np.log(q / p))),
    }


def _pdist2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x2 = np.sum(x * x, axis=1, keepdims=True)
    y2 = np.sum(y * y, axis=1, keepdims=True).T
    return np.maximum(x2 + y2 - 2.0 * (x @ y.T), 0.0)


def _median_heuristic_sigma(x: np.ndarray, y: np.ndarray, max_points: int = 500) -> float:
    rng = np.random.default_rng(42)
    if len(x) > max_points:
        x = x[rng.choice(len(x), size=max_points, replace=False)]
    if len(y) > max_points:
        y = y[rng.choice(len(y), size=max_points, replace=False)]

    d2 = _pdist2(np.vstack([x, y]), np.vstack([x, y]))
    d2 = d2[np.triu_indices_from(d2, k=1)]
    d2 = d2[d2 > 0]
    if len(d2) == 0:
        return 1.0
    return float(max(np.sqrt(np.median(d2)), 1e-6))


def mmd_rbf(real, fake, sigma: float | None = None, max_samples: int = 1000) -> dict:
    """MMD with an RBF kernel on whole windows (median-heuristic bandwidth).

    Returns the square root of the unbiased MMD^2 estimate (negative estimates count as 0),
    on at most max_samples windows per set.
    """
    x, y = flatten_windows(real), flatten_windows(fake)

    rng = np.random.default_rng(42)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), size=max_samples, replace=False)]
    if len(y) > max_samples:
        y = y[rng.choice(len(y), size=max_samples, replace=False)]

    if sigma is None:
        sigma = _median_heuristic_sigma(x, y)

    def rbf(a, b):
        return np.exp(-_pdist2(a, b) / (2.0 * sigma * sigma))

    k_xx, k_yy, k_xy = rbf(x, x), rbf(y, y), rbf(x, y)
    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)

    n, m = len(x), len(y)
    term_xx = k_xx.sum() / (n * (n - 1)) if n > 1 else 0.0
    term_yy = k_yy.sum() / (m * (m - 1)) if m > 1 else 0.0

    mmd2 = term_xx + term_yy - 2.0 * k_xy.mean()
    return {"mmd": float(np.sqrt(max(mmd2, 0.0))), "rbf_sigma": float(sigma)}


def discriminative_score(real, fake, test_size: float = 0.3, random_state: int = 42) -> dict:
    """|accuracy - 0.5| of an MLP trained to tell real from synthetic windows."""
    x = np.vstack([flatten_windows(real), flatten_windows(fake)])
    y = np.concatenate([np.ones(len(real), dtype=int), np.zeros(len(fake), dtype=int)])

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
        max_iter=500, random_state=random_state,
    )
    clf.fit(x_train, y_train)
    acc = accuracy_score(y_test, clf.predict(x_test))
    return {"classifier_accuracy": float(acc), "d_score": float(abs(acc - 0.5))}


def _acf_1d(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    var = np.var(x)
    if var < 1e-12:
        return np.zeros(max_lag + 1, dtype=np.float64)

    out = np.empty(max_lag + 1, dtype=np.float64)
    out[0] = 1.0
    for lag in range(1, max_lag + 1):
        out[lag] = np.dot(x[:-lag], x[lag:]) / ((len(x) - lag) * var)
    return out


def mean_acf(data: np.ndarray, max_lag: int = 24) -> np.ndarray:
    windows = data[..., 0] if data.shape[-1] == 1 else data.mean(axis=-1)
    return np.stack([_acf_1d(w, max_lag) for w in windows]).mean(axis=0)


def acf_l2_distance(real, fake, max_lag: int = 24) -> dict:
    """L2 distance between the mean autocorrelation functions (lags 0..max_lag)."""
    real_acf, fake_acf = mean_acf(real, max_lag), mean_acf(fake, max_lag)
    return {"acf_l2": float(np.linalg.norm(real_acf - fake_acf))}


def peak_statistics(real, fake) -> dict:
    """Absolute error of the 95th and 99th percentiles of all values."""
    real_p = np.percentile(real.reshape(-1), [95, 99])
    fake_p = np.percentile(fake.reshape(-1), [95, 99])
    return {
        "real_p95": float(real_p[0]), "real_p99": float(real_p[1]),
        "fake_p95": float(fake_p[0]), "fake_p99": float(fake_p[1]),
        "p95_error": float(abs(real_p[0] - fake_p[0])),
        "p99_error": float(abs(real_p[1] - fake_p[1])),
    }


def all_metrics(real, fake, acf_max_lag: int = 24, mmd_max_samples: int = 1000) -> dict:
    """The fidelity metrics of Table 5 for one real/synthetic pair."""
    out = {"n_real_windows": int(len(real)), "n_fake_windows": int(len(fake))}
    out.update(kl_divergence_bidirectional(real, fake, num_bins=100))
    out.update(mmd_rbf(real, fake, sigma=None, max_samples=mmd_max_samples))
    # D-score: mean and sample std over ten classifier seeds (random_state 0-9)
    d = [discriminative_score(real, fake, test_size=0.3, random_state=s)["d_score"] for s in range(10)]
    out.update({"d_score": float(np.mean(d)), "d_score_std": float(np.std(d, ddof=1))})
    out.update(acf_l2_distance(real, fake, max_lag=acf_max_lag))
    out.update(peak_statistics(real, fake))
    return out
