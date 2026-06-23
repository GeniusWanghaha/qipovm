from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.datasets import load_smoke_digits
from src.data.episodic_sampler import Episode, build_episode_list
from src.metrics.classification import id_accuracy, macro_f1
from src.metrics.open_set import expected_calibration_error, fpr_at_95_tpr, ood_auroc
from src.models.adaptive_subspace import AdaptiveSubspace
from src.models.gaussian_proto import GaussianProto, LowRankBilinear
from src.models.kernel_baselines import RBFSupportClassifier, RFFProto
from src.models.prototypical import CosineProto, EuclideanProto, FidelityProto, RandomHead
from src.models.qipovm import QIPOVMProto
from src.models.scoring import config_hash_for_method, l2_normalize_rows, softmax
from src.utils.io import ensure_dirs


BASELINE_METHODS = [
    "random",
    "euclidean",
    "cosine",
    "fidelity",
    "rbf",
    "projector",
    "gaussian",
    "bilinear",
    "rff",
]


def smoke_data() -> tuple[np.ndarray, np.ndarray]:
    return load_smoke_digits()


def make_head(method: str, seed: int, params: dict[str, Any] | None = None):
    params = params or {}
    if method == "random":
        return RandomHead(seed=seed)
    if method == "euclidean":
        return EuclideanProto()
    if method == "cosine":
        return CosineProto()
    if method == "fidelity":
        return FidelityProto()
    if method == "rbf":
        return RBFSupportClassifier(gamma=float(params.get("gamma", 1.0)))
    if method == "projector":
        return AdaptiveSubspace(rank=params.get("rank", "full"))
    if method == "gaussian":
        return GaussianProto(shrinkage=float(params.get("shrinkage", 0.2)))
    if method == "bilinear":
        return LowRankBilinear(rank=params.get("rank", "full"))
    if method == "rff":
        return RFFProto(gamma=float(params.get("gamma", 1.0)), dim=int(params.get("dim", 64)), seed=seed)
    if method == "qipovm":
        return QIPOVMProto(
            lambda_prior=float(params.get("lambda_prior", 0.1)),
            rank=params.get("rank", "full"),
            score=params.get("score", "g_max"),
            normalize=bool(params.get("normalize", True)),
            random_subspace=bool(params.get("random_subspace", False)),
            random_povm=bool(params.get("random_povm", False)),
            seed=seed,
        )
    raise ValueError(f"unknown method: {method}")


def reduce_features(x: np.ndarray, dim: int | None) -> np.ndarray:
    if dim is None or dim >= x.shape[1]:
        return l2_normalize_rows(x)
    # Deterministic PCA via SVD on the whole smoke feature matrix. For real datasets
    # this should be fit on train/validation only; smoke digits has fixed raw features.
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    z = xc @ vt[:dim].T
    return l2_normalize_rows(z)


def evaluate_episode(
    x: np.ndarray,
    ep: Episode,
    shots: int,
    method: str,
    params: dict[str, Any] | None = None,
    dataset: str = "smoke_digits",
) -> dict[str, Any]:
    params = params or {}
    start = time.perf_counter()
    head = make_head(method, ep.seed + ep.episode_id, params)
    xs, ys = x[ep.support_idx], ep.support_y
    xq, yq = x[ep.query_idx], ep.query_y
    xo = x[ep.unknown_idx]
    head.fit(xs, ys, len(ep.known_classes))
    q_scores = head.scores(xq)
    o_scores = head.scores(xo)
    q_known = _known_score(head, q_scores, xq)
    o_known = _known_score(head, o_scores, xo)
    probs = softmax(q_scores)
    pred = np.argmax(q_scores, axis=1)
    correct = pred == yq
    runtime = time.perf_counter() - start
    variant = ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "default"
    notes = ""
    if method == "qipovm":
        notes = (
            f"completeness_error={head.completeness_error():.3e};"
            f"min_eig={head.min_eigenvalue():.3e};signed_features"
        )
    return {
        "dataset": dataset,
        "split": "test",
        "seed": ep.seed,
        "episode_id": ep.episode_id,
        "ways": len(ep.known_classes),
        "shots": shots,
        "method": method,
        "variant": variant,
        "id_acc": id_accuracy(q_scores, yq),
        "ood_auroc": ood_auroc(q_known, o_known),
        "fpr95": fpr_at_95_tpr(q_known, o_known),
        "ece": expected_calibration_error(np.max(probs, axis=1), correct),
        "macro_f1": macro_f1(q_scores, yq),
        "runtime_sec": runtime,
        "param_count": _param_count(head),
        "config_hash": config_hash_for_method(method, params),
        "notes": notes,
    }


def _known_score(head: Any, raw_scores: np.ndarray, x: np.ndarray) -> np.ndarray:
    if hasattr(head, "known_score"):
        return head.known_score(x)
    return np.max(raw_scores, axis=1)


def _param_count(head: Any) -> int:
    total = 0
    for value in vars(head).values():
        if isinstance(value, np.ndarray):
            total += value.size
        elif isinstance(value, list):
            total += sum(v.size for v in value if isinstance(v, np.ndarray))
    return int(total)


def run_methods(
    config: dict[str, Any],
    methods: list[str],
    method_params: dict[str, dict[str, Any]] | None = None,
    episodes_override: int | None = None,
) -> pd.DataFrame:
    x, y = smoke_data()
    dim = config.get("feature_dim")
    x = reduce_features(x, int(dim) if dim is not None else None)
    method_params = method_params or {}
    rows = []
    for shots in config["shots"]:
        seed = int(config.get("seeds", [2026 + int(shots)])[0] if len(config.get("seeds", [])) == 1 else 2026 + int(shots))
        # Smoke spec fixes one seed per shot: 2026 + shot.
        episodes = build_episode_list(
            y,
            config["id_classes"],
            config["ood_classes"],
            int(config["ways"]),
            int(shots),
            int(config["known_query_per_class"]),
            int(config["unknown_query"]),
            int(episodes_override or config["episodes"]),
            seed,
        )
        for ep in episodes:
            for method in methods:
                params = method_params.get(method, {})
                rows.append(evaluate_episode(x, ep, int(shots), method, params, config["dataset"]))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    agg = {
        "id_acc": ["mean", "std"],
        "ood_auroc": ["mean", "std"],
        "fpr95": ["mean", "std"],
        "ece": ["mean", "std"],
        "macro_f1": ["mean", "std"],
        "runtime_sec": ["mean", "sum"],
    }
    out = df.groupby(["dataset", "shots", "method", "variant"], dropna=False).agg(agg)
    out.columns = ["_".join(c) for c in out.columns]
    return out.reset_index()


def write_outputs(df: pd.DataFrame, raw_path: str, summary_path: str | None = None) -> list[str]:
    ensure_dirs(Path(raw_path).parent)
    df.to_csv(raw_path, index=False)
    outputs = [raw_path]
    if summary_path:
        ensure_dirs(Path(summary_path).parent)
        summarize(df).to_csv(summary_path, index=False)
        outputs.append(summary_path)
    return outputs

