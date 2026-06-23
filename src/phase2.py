from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.datasets import load_smoke_digits, l2_normalize
from src.data.episodic_sampler import Episode, build_episode_list
from src.metrics.classification import id_accuracy, macro_f1
from src.metrics.open_set import expected_calibration_error, fpr_at_95_tpr, ood_auroc
from src.metrics.statistics import paired_stats
from src.models.adaptive_subspace import AdaptiveSubspace
from src.models.calibrated_projector import (
    LogisticProjectorCalibrator,
    NormalizedProjectorMass,
    ProjectorUnknownPrior,
    RidgeProjector,
    TemperatureProjector,
    projector_features,
)
from src.models.prototypical import CosineProto
from src.models.qipovm import HybridProjectorQIPOVM, QIPOVMProto
from src.models.scoring import config_hash_for_method, l2_normalize_rows, softmax


@dataclass
class MethodSpec:
    name: str
    family: str
    params: dict[str, Any]
    is_classical: bool


CLASSICAL_SPECS = [
    MethodSpec("cosine", "cosine", {}, True),
    MethodSpec("projector", "projector", {"rank": "full"}, True),
    MethodSpec("temperature_projector", "temperature_projector", {"temperature": 1.0}, True),
    MethodSpec("ridge_projector", "ridge_projector", {"alpha": 0.1}, True),
    MethodSpec("normalized_projector_mass", "normalized_projector_mass", {}, True),
    MethodSpec("projector_unknown_prior", "projector_unknown_prior", {"lambda_prior": 0.1}, True),
    MethodSpec("logistic_calibrated_projector", "logistic_calibrated_projector", {}, True),
]


QIPOVM_SPECS = [
    MethodSpec("fixed_qipovm", "qipovm", {"lambda_prior": 0.1, "rank": "full", "score": "g_max"}, False),
    MethodSpec("lambda_by_k_qipovm", "qipovm", {"lambda_prior": 0.3, "rank": "full", "score": "g_max", "lambda_schedule": "inv_k"}, False),
    MethodSpec("lambda_by_rank_qipovm", "qipovm", {"lambda_prior": 0.3, "rank": "full", "score": "g_max", "lambda_schedule": "by_rank"}, False),
    MethodSpec("lambda_by_overlap_qipovm", "qipovm", {"lambda_prior": 0.1, "rank": "full", "score": "g_max", "lambda_schedule": "overlap_mul"}, False),
    MethodSpec("hybrid_projector_qipovm", "hybrid", {"lambda_prior": 0.1, "rank": "full", "score": "g_max", "hybrid_beta": 0.5}, False),
    MethodSpec("low_shot_gate_qipovm", "low_shot_gate", {"k_gate": 5, "lambda_prior": 0.1, "rank": "full"}, False),
]


def load_digits_phase2() -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    x, y = load_smoke_digits()
    return x, y, [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]


def make_phase2_head(spec: MethodSpec, seed: int, shots: int):
    p = dict(spec.params)
    if spec.family == "cosine":
        return CosineProto()
    if spec.family == "projector":
        return AdaptiveSubspace(rank=p.get("rank", "full"))
    if spec.family == "temperature_projector":
        return TemperatureProjector(temperature=p.get("temperature", 1.0), rank=p.get("rank", "full"))
    if spec.family == "ridge_projector":
        return RidgeProjector(alpha=p.get("alpha", 0.1), rank=p.get("rank", "full"))
    if spec.family == "normalized_projector_mass":
        return NormalizedProjectorMass(rank=p.get("rank", "full"))
    if spec.family == "projector_unknown_prior":
        return ProjectorUnknownPrior(lambda_prior=p.get("lambda_prior", 0.1), rank=p.get("rank", "full"))
    if spec.family == "qipovm":
        return QIPOVMProto(seed=seed, k_shot=shots, **p)
    if spec.family == "hybrid":
        return HybridProjectorQIPOVM(seed=seed, k_shot=shots, **p)
    if spec.family == "low_shot_gate":
        if shots <= int(p.get("k_gate", 5)):
            return QIPOVMProto(seed=seed, k_shot=shots, lambda_prior=p.get("lambda_prior", 0.1), rank=p.get("rank", "full"))
        return AdaptiveSubspace(rank=p.get("rank", "full"))
    raise ValueError(f"Unknown family {spec.family}")


def evaluate_spec_episode(
    x: np.ndarray,
    ep: Episode,
    shots: int,
    spec: MethodSpec,
    dataset: str,
    calibrator: LogisticProjectorCalibrator | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    xs, ys = x[ep.support_idx], ep.support_y
    xq, yq = x[ep.query_idx], ep.query_y
    xo = x[ep.unknown_idx]
    if spec.family == "logistic_calibrated_projector":
        proj = AdaptiveSubspace(rank="full").fit(xs, ys, len(ep.known_classes))
        q_raw = proj.scores(xq)
        o_raw = proj.scores(xo)
        q_known = calibrator.known_probability(q_raw) if calibrator else q_raw.max(axis=1)
        o_known = calibrator.known_probability(o_raw) if calibrator else o_raw.max(axis=1)
        q_scores = q_raw
        head = proj
    else:
        head = make_phase2_head(spec, ep.seed + ep.episode_id, shots)
        head.fit(xs, ys, len(ep.known_classes))
        q_scores = head.scores(xq)
        o_scores = head.scores(xo)
        if hasattr(head, "known_score"):
            q_known = head.known_score(xq)
            o_known = head.known_score(xo)
        else:
            q_known = q_scores.max(axis=1)
            o_known = o_scores.max(axis=1)
    probs = softmax(q_scores)
    pred = np.argmax(q_scores, axis=1)
    correct = pred == yq
    params = dict(spec.params)
    return {
        "dataset": dataset,
        "split": "test",
        "seed": ep.seed,
        "episode_id": ep.episode_id,
        "ways": len(ep.known_classes),
        "shots": shots,
        "method": spec.name,
        "variant": ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "default",
        "id_acc": id_accuracy(q_scores, yq),
        "ood_auroc": ood_auroc(q_known, o_known),
        "fpr95": fpr_at_95_tpr(q_known, o_known),
        "ece": expected_calibration_error(np.max(probs, axis=1), correct),
        "macro_f1": macro_f1(q_scores, yq),
        "runtime_sec": time.perf_counter() - start,
        "param_count": int(sum(v.size for v in vars(head).values() if isinstance(v, np.ndarray))),
        "config_hash": config_hash_for_method(spec.name, params),
        "notes": "phase2",
    }


def select_specs_on_validation(
    x: np.ndarray,
    y: np.ndarray,
    dataset: str,
    id_classes: list[int],
    ood_classes: list[int],
    shots: int,
    validation_episodes: int,
    seed: int,
    known_query_per_class: int,
    unknown_query: int,
) -> tuple[list[MethodSpec], dict[str, LogisticProjectorCalibrator]]:
    candidates = build_candidate_specs(shots)
    val_eps = build_episode_list(
        y, id_classes, ood_classes, 5, shots, known_query_per_class, unknown_query, validation_episodes, seed + 10_000
    )
    calibrators = {"logistic_calibrated_projector": fit_logistic_projector_calibrator(x, val_eps)}
    selected = []
    for name in sorted(set(c.name for c in candidates)):
        group = [c for c in candidates if c.name == name]
        best = None
        best_score = -np.inf
        for spec in group:
            rows = [
                evaluate_spec_episode(x, ep, shots, spec, dataset, calibrators.get(spec.name))
                for ep in val_eps[: min(validation_episodes, 80)]
            ]
            mean_auroc = float(np.mean([r["ood_auroc"] for r in rows]))
            if mean_auroc > best_score:
                best = spec
                best_score = mean_auroc
        selected.append(best)
    return selected, calibrators


def build_candidate_specs(shots: int) -> list[MethodSpec]:
    specs: list[MethodSpec] = [
        MethodSpec("cosine", "cosine", {}, True),
        MethodSpec("projector", "projector", {"rank": "full"}, True),
        MethodSpec("normalized_projector_mass", "normalized_projector_mass", {}, True),
        MethodSpec("logistic_calibrated_projector", "logistic_calibrated_projector", {}, True),
    ]
    for t in [0.25, 0.5, 1, 2, 4, 8]:
        specs.append(MethodSpec("temperature_projector", "temperature_projector", {"temperature": t}, True))
    for alpha in [0.001, 0.01, 0.1, 1, 10]:
        specs.append(MethodSpec("ridge_projector", "ridge_projector", {"alpha": alpha}, True))
    for lam in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        specs.append(MethodSpec("projector_unknown_prior", "projector_unknown_prior", {"lambda_prior": lam}, True))
        specs.append(MethodSpec("fixed_qipovm", "qipovm", {"lambda_prior": lam, "rank": "full", "score": "g_max"}, False))
        for schedule in ["fixed", "inv_k", "inv_sqrt_k"]:
            specs.append(
                MethodSpec(
                    "lambda_by_k_qipovm",
                    "qipovm",
                    {"lambda_prior": lam, "rank": "full", "score": "g_max", "lambda_schedule": schedule},
                    False,
                )
            )
        specs.append(
            MethodSpec(
                "lambda_by_rank_qipovm",
                "qipovm",
                {"lambda_prior": lam, "rank": "full", "score": "g_max", "lambda_schedule": "by_rank"},
                False,
            )
        )
        for schedule in ["overlap_mul", "overlap_div"]:
            specs.append(
                MethodSpec(
                    "lambda_by_overlap_qipovm",
                    "qipovm",
                    {"lambda_prior": lam, "rank": "full", "score": "g_max", "lambda_schedule": schedule},
                    False,
                )
            )
    for score in ["g_max", "g_sum", "g_margin", "g_ratio"]:
        specs.append(MethodSpec("fixed_qipovm", "qipovm", {"lambda_prior": 0.1, "rank": "full", "score": score}, False))
    for beta in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        specs.append(
            MethodSpec(
                "hybrid_projector_qipovm",
                "hybrid",
                {"lambda_prior": 0.1, "rank": "full", "score": "g_max", "hybrid_beta": beta},
                False,
            )
        )
    for gate in [1, 3, 5]:
        specs.append(MethodSpec("low_shot_gate_qipovm", "low_shot_gate", {"k_gate": gate}, False))
    return specs


def fit_logistic_projector_calibrator(x: np.ndarray, val_eps: list[Episode]) -> LogisticProjectorCalibrator:
    feats = []
    labels = []
    for ep in val_eps:
        proj = AdaptiveSubspace(rank="full").fit(x[ep.support_idx], ep.support_y, len(ep.known_classes))
        q_raw = proj.scores(x[ep.query_idx])
        o_raw = proj.scores(x[ep.unknown_idx])
        feats.append(projector_features(q_raw))
        feats.append(projector_features(o_raw))
        labels.append(np.ones(len(q_raw), dtype=int))
        labels.append(np.zeros(len(o_raw), dtype=int))
    return LogisticProjectorCalibrator().fit(np.vstack(feats), np.concatenate(labels))


def run_phase2_episode_grid(
    x: np.ndarray,
    y: np.ndarray,
    dataset: str,
    id_classes: list[int],
    ood_classes: list[int],
    shots_list: list[int],
    episodes: int,
    validation_episodes: int,
    seeds: list[int],
    known_query_per_class: int,
    unknown_query: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    selections = []
    for shots in shots_list:
        selected, calibrators = select_specs_on_validation(
            x, y, dataset, id_classes, ood_classes, shots, validation_episodes, seeds[0], known_query_per_class, unknown_query
        )
        for spec in selected:
            selections.append({"dataset": dataset, "shots": shots, "method": spec.name, **spec.params})
        for seed in seeds:
            eps = build_episode_list(
                y, id_classes, ood_classes, 5, shots, known_query_per_class, unknown_query, episodes, seed + shots * 100
            )
            for ep in eps:
                for spec in selected:
                    rows.append(evaluate_spec_episode(x, ep, shots, spec, dataset, calibrators.get(spec.name)))
    return pd.DataFrame(rows), pd.DataFrame(selections)


def summarize_phase2(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["dataset", "shots", "method", "variant"], dropna=False)[
            ["id_acc", "ood_auroc", "fpr95", "ece", "macro_f1", "runtime_sec"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    out.columns = ["_".join(c).rstrip("_") for c in out.columns]
    return out


def phase2_paired_stats(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for (dataset, shots), group in df.groupby(["dataset", "shots"]):
        classical = [
            m
            for m in group["method"].unique()
            if not any(k in m for k in ["qipovm", "hybrid"])
        ]
        means = group[group["method"].isin(classical)].groupby("method")["ood_auroc"].mean()
        if means.empty:
            continue
        strongest = str(means.idxmax())
        for method in [m for m in group["method"].unique() if "qipovm" in m or "hybrid" in m]:
            st = paired_stats(group, method, strongest, "ood_auroc")
            if not st.empty:
                st["method_b"] = "strongest:" + strongest
                frames.append(st)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save_phase2_figures(summary: pd.DataFrame, paired: pd.DataFrame, prefix: str) -> None:
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    for method, g in summary.groupby("method"):
        if method in ["cosine", "projector", "fixed_qipovm", "lambda_by_k_qipovm", "hybrid_projector_qipovm", "ridge_projector", "logistic_calibrated_projector"]:
            plt.plot(g["shots"], g["ood_auroc_mean"], marker="o", label=method)
    plt.xlabel("K shots")
    plt.ylabel("OOD AUROC")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/figures/phase2_digits_kdiag_auroc_by_k.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    if not paired.empty:
        for method, g in paired.groupby("method_a"):
            plt.plot(g["shots"], g["paired_delta"], marker="o", label=method)
        plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("K shots")
    plt.ylabel("Delta vs strongest classical")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/figures/phase2_digits_kdiag_delta_vs_projector.png", dpi=160)
    plt.close()

    lam = summary[summary["method"].isin(["fixed_qipovm", "lambda_by_k_qipovm", "lambda_by_rank_qipovm", "lambda_by_overlap_qipovm"])]
    pivot = lam.pivot_table(index="method", columns="shots", values="ood_auroc_mean")
    plt.figure(figsize=(7, 3))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(label="OOD AUROC")
    plt.tight_layout()
    plt.savefig("results/figures/phase2_digits_lambda_heatmap.png", dpi=160)
    plt.close()
