from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        means.append(rng.choice(x, size=len(x), replace=True).mean())
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def effect_size(delta: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=float)
    std = delta.std(ddof=1) if len(delta) > 1 else 0.0
    if std == 0:
        return 0.0
    return float(delta.mean() / std)


def paired_stats(
    df: pd.DataFrame,
    method_a: str = "qipovm",
    method_b: str = "cosine",
    metric: str = "ood_auroc",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = group_cols or ["dataset", "shots"]
    rows = []
    for key, group in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        pivot = group.pivot_table(
            index=["seed", "episode_id"],
            columns="method",
            values=metric,
            aggfunc="mean",
        )
        if method_a not in pivot or method_b not in pivot:
            continue
        paired = pivot[[method_a, method_b]].dropna()
        if paired.empty:
            continue
        delta = (paired[method_a] - paired[method_b]).to_numpy()
        ci_lo, ci_hi = bootstrap_ci(delta)
        try:
            stat, p = wilcoxon(delta)
        except Exception:
            stat, p = float("nan"), float("nan")
        row = dict(zip(group_cols, key))
        row.update(
            {
                "method_a": method_a,
                "method_b": method_b,
                "metric": metric,
                "n_pairs": len(delta),
                "mean_a": float(paired[method_a].mean()),
                "mean_b": float(paired[method_b].mean()),
                "paired_delta": float(delta.mean()),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "wilcoxon_stat": float(stat),
                "wilcoxon_p": float(p),
                "win_rate": float(np.mean(delta > 0)),
                "effect_size": effect_size(delta),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def all_main_comparisons(df: pd.DataFrame, metric: str = "ood_auroc") -> pd.DataFrame:
    targets = ["cosine", "projector", "rbf", "rff", "gaussian"]
    frames = [paired_stats(df, "qipovm", method, metric) for method in targets]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def strongest_baseline_stats(df: pd.DataFrame, metric: str = "ood_auroc") -> pd.DataFrame:
    rows = []
    for (dataset, shots), group in df.groupby(["dataset", "shots"]):
        baseline_methods = [m for m in group["method"].unique() if m != "qipovm"]
        means = group[group["method"].isin(baseline_methods)].groupby("method")[metric].mean()
        if means.empty:
            continue
        strongest = str(means.idxmax())
        stats = paired_stats(group, "qipovm", strongest, metric)
        if not stats.empty:
            stats["method_b"] = "strongest:" + strongest
            rows.append(stats)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

