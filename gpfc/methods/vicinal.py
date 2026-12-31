"""Training-only vicinal samples for VJM-GP."""

from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gpfc.experiment.run_single import atomic_write


VICINAL_RNG_STREAM = 0x564A4D


@dataclass(frozen=True)
class VicinalData:
    X: np.ndarray
    partners: np.ndarray
    lambdas: np.ndarray
    tau: int
    mu: float
    cv_r2: float
    forced_acceptances: int
    preparation_time_s: float = 0.0
    split_sha256: str = ""


def vicinal_rng(seed):
    return np.random.default_rng(np.random.SeedSequence([seed, VICINAL_RNG_STREAM]))


def synthesize(X, y, rng, seed, K=10, gamma=0.5, *, cv_X=None, cv_y=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if (X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 5
            or X.shape[1] < 1 or not np.isfinite(X).all() or not np.isfinite(y).all()):
        raise ValueError("Vicinal synthesis requires at least five finite training rows")
    if type(K) is not int or K < 1 or gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("Invalid vicinal K or label-kernel gamma")
    if (cv_X is None) != (cv_y is None):
        raise ValueError("cv_X and cv_y must be provided together")
    cv_X = X if cv_X is None else np.asarray(cv_X, dtype=float)
    cv_y = y if cv_y is None else np.asarray(cv_y, dtype=float)
    if (cv_X.shape != X.shape or cv_y.shape != y.shape
            or not np.isfinite(cv_X).all() or not np.isfinite(cv_y).all()):
        raise ValueError("CV data must match the outer training rows")

    estimator = ExtraTreesRegressor(n_estimators=100, random_state=seed, n_jobs=1)
    cv_estimator = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), estimator),
        transformer=StandardScaler(),
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_r2 = float(np.mean(cross_val_score(
        cv_estimator, cv_X, cv_y, cv=cv, scoring="r2", n_jobs=1, error_score="raise"
    )))
    if not np.isfinite(cv_r2):
        raise ValueError("Extra Trees CV R² is not finite")
    tau, mu = (1, 0.05) if cv_r2 >= 0.5 else (10, np.inf)
    if np.isfinite(mu):
        estimator.fit(X, y)

    logp = -gamma * (y[:, None] - y[None, :]) ** 2
    np.fill_diagonal(logp, -np.inf)
    logp -= np.max(logp, axis=1, keepdims=True)
    weights = np.exp(logp)
    cdf = np.cumsum(weights / weights.sum(axis=1, keepdims=True), axis=1)
    cdf[:, -1] = 1.0

    n = len(y)
    rows = np.tile(np.arange(n), K)
    Xvic = np.empty((K * n, X.shape[1]), dtype=float)
    partners = np.empty(K * n, dtype=int)
    lambdas = np.empty(K * n, dtype=float)
    pending = np.arange(K * n)
    forced = 0
    for attempt in range(100):
        if not len(pending):
            break
        indices = rows[pending]
        u = rng.random(len(pending))
        other = (cdf[indices] <= u[:, None]).sum(axis=1)
        lam = rng.beta(10.0 * 10.0 ** (attempt // 10), 10.0, len(pending))
        candidate = lam[:, None] * X[indices] + (1 - lam[:, None]) * X[other]
        if np.isfinite(mu):
            prediction = estimator.predict(candidate)
            lower = (lam - mu) * y[indices] + (1 - lam + mu) * y[other]
            upper = (lam + mu) * y[indices] + (1 - lam - mu) * y[other]
            accepted = ((prediction >= np.minimum(lower, upper))
                        & (prediction <= np.maximum(lower, upper)))
        else:
            accepted = np.ones(len(pending), dtype=bool)
        if attempt == 99:
            forced = int((~accepted).sum())
            accepted[:] = True
        selected = pending[accepted]
        Xvic[selected] = candidate[accepted]
        partners[selected] = other[accepted]
        lambdas[selected] = lam[accepted]
        pending = pending[~accepted]

    return VicinalData(
        X=Xvic,
        partners=partners.reshape(K, n),
        lambdas=lambdas.reshape(K, n),
        tau=tau,
        mu=mu,
        cv_r2=cv_r2,
        forced_acceptances=forced,
    )


def save_vicinal(path, vicinal, fingerprint):
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        fingerprint=np.asarray(fingerprint),
        split_sha256=np.asarray(vicinal.split_sha256),
        X=vicinal.X,
        partners=vicinal.partners,
        lambdas=vicinal.lambdas,
        tau=np.asarray(vicinal.tau),
        mu=np.asarray(vicinal.mu),
        cv_r2=np.asarray(vicinal.cv_r2),
        forced_acceptances=np.asarray(vicinal.forced_acceptances),
        preparation_time_s=np.asarray(vicinal.preparation_time_s),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, buffer.getvalue())


def load_vicinal(path, expected_fingerprint=None):
    with np.load(path, allow_pickle=False) as archive:
        fingerprint = str(archive["fingerprint"].item())
        if expected_fingerprint is not None and fingerprint != expected_fingerprint:
            raise ValueError("Vicinal data fingerprint mismatch")
        result = VicinalData(
            X=archive["X"].copy(),
            partners=archive["partners"].copy(),
            lambdas=archive["lambdas"].copy(),
            tau=int(archive["tau"]),
            mu=float(archive["mu"]),
            cv_r2=float(archive["cv_r2"]),
            forced_acceptances=int(archive["forced_acceptances"]),
            preparation_time_s=float(archive["preparation_time_s"]),
            split_sha256=str(archive["split_sha256"].item()),
        )
    if (result.X.ndim != 2 or result.partners.ndim != 2
            or result.partners.shape != result.lambdas.shape
            or result.partners.shape[1] == 0
            or result.X.shape[0] != result.partners.size
            or not np.isfinite(result.X).all() or not np.isfinite(result.lambdas).all()
            or np.any(result.partners < 0) or np.any(result.partners >= result.partners.shape[1])
            or not np.isfinite(result.cv_r2) or result.tau < 1
            or result.preparation_time_s < 0):
        raise ValueError("Vicinal data file is malformed")
    return result
