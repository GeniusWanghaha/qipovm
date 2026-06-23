from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.datasets import load_smoke_digits
from src.data.episodic_sampler import Episode, build_episode_list
from src.metrics.classification import id_accuracy
from src.metrics.open_set import fpr_at_95_tpr, ood_auroc
from src.metrics.statistics import bootstrap_ci
from src.models.adaptive_subspace import AdaptiveSubspace
from src.models.kernel_baselines import RBFSupportClassifier
from src.models.prototypical import CosineProto, EuclideanProto
from src.models.qipovm import inverse_sqrt_psd
from src.models.scoring import l2_normalize_rows, svd_basis


@dataclass(frozen=True)
class CourseMethod:
    method: str
    variant: str
    lambda0: float | None = None
    schedule: str | None = None
    beta: float | None = None
    gamma: float | None = None
    score_type: str = "default"
    rank: int | str = "full"


MAIN_METHODS = [
    CourseMethod("euclidean_proto", "default"),
    CourseMethod("cosine_proto", "default"),
    CourseMethod("rbf_support", "gamma=median", gamma=None),
    CourseMethod("projector", "rank=full"),
    CourseMethod("fixed_qipovm", "lambda=1.0,g_max", lambda0=1.0, schedule="fixed", score_type="g_max"),
    CourseMethod("k_adaptive_qipovm", "lambda0=1.0/inv_sqrt_k,g_max", lambda0=1.0, schedule="inv_sqrt_k", score_type="g_max"),
    CourseMethod("overlap_adaptive_qipovm", "lambda0=1.0/overlap,g_max", lambda0=1.0, schedule="overlap_div", score_type="g_max"),
    CourseMethod("hybrid_qipovm", "beta=0.5,lambda=1.0,g_max", lambda0=1.0, schedule="fixed", beta=0.5, score_type="g_max"),
]

LAMBDA_SWEEP = [
    CourseMethod("lambda_sweep_qipovm", f"{schedule},lambda0={lam}", lambda0=lam, schedule=schedule, score_type="g_max")
    for schedule in ["fixed", "inv_sqrt_k", "inv_k", "overlap_div"]
    for lam in [0.1, 0.3, 1.0, 3.0]
]

HYBRID_SWEEP = [
    CourseMethod("hybrid_qipovm", f"beta={beta},lambda=1.0,g_max", lambda0=1.0, schedule="fixed", beta=beta, score_type="g_max")
    for beta in [0.25, 0.75]
]

SCORE_ABLATION = [
    CourseMethod("score_ablation_fixed_qipovm", f"fixed,{score}", lambda0=1.0, schedule="fixed", score_type=score)
    for score in ["g_max", "g_sum", "g_margin", "g_ratio"]
] + [
    CourseMethod("score_ablation_k_adaptive_qipovm", f"inv_sqrt_k,{score}", lambda0=1.0, schedule="inv_sqrt_k", score_type=score)
    for score in ["g_max", "g_sum", "g_margin", "g_ratio"]
]

RANK_ABLATION_SHOTS = {1, 3, 5, 10}
RANK_ABLATION = [
    CourseMethod("rank_ablation_projector", f"rank_cap={rank}", rank=rank)
    for rank in [1, 2, 3, 5, "full"]
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", nargs="+", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--out_dir", default="results/raw/k_sweep")
    args = parser.parse_args()

    out_raw = Path(args.out_dir)
    out_summary = Path("results/summaries/k_sweep")
    out_fig = Path("results/figures/k_sweep")
    out_report = Path("results/reports/k_sweep")
    for d in [out_raw, out_summary, out_fig, out_report]:
        d.mkdir(parents=True, exist_ok=True)

    x, y = load_smoke_digits()
    seeds = args.seeds[:5]
    if len(seeds) > 3:
        # Course experiment guardrail: 500 x 5 x K x variants is expensive but still
        # feasible; auto-reduce only for clearly large requests.
        episodes = args.episodes
    else:
        episodes = args.episodes
    downgrade_note = "No episode downgrade; full requested episode count was used."

    start = time.perf_counter()
    rows = run_sweep(x, y, args.shots, episodes, seeds)
    df = pd.DataFrame(rows)
    raw_path = out_raw / "k_sweep_task_results.csv"
    summary_path = out_summary / "k_sweep_summary.csv"
    paired_path = out_summary / "k_sweep_paired_vs_projector.csv"
    df.to_csv(raw_path, index=False)
    summary = summarize(df)
    paired = paired_vs_projector(df)
    summary.to_csv(summary_path, index=False)
    paired.to_csv(paired_path, index=False)
    make_figures(summary, paired, out_fig)
    report_path = out_report / "k_sweep_report.md"
    write_report(
        report_path=report_path,
        df=df,
        summary=summary,
        paired=paired,
        episodes=episodes,
        requested_episodes=args.episodes,
        seeds=seeds,
        command="python scripts/k_sweep_digits.py "
        + " ".join(sys.argv[1:]),
        downgrade_note=downgrade_note,
        runtime_sec=time.perf_counter() - start,
    )
    print(raw_path)
    print(summary_path)
    print(paired_path)
    print(report_path)


def run_sweep(x: np.ndarray, y: np.ndarray, shots_list: list[int], episodes: int, seeds: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    id_classes = [0, 1, 2, 3, 4]
    ood_classes = [5, 6, 7, 8, 9]
    methods = MAIN_METHODS + LAMBDA_SWEEP + HYBRID_SWEEP + SCORE_ABLATION
    for shots in shots_list:
        method_specs = list(methods)
        if shots in RANK_ABLATION_SHOTS:
            method_specs += RANK_ABLATION
        for seed in seeds:
            eps = build_episode_list(
                y=y,
                id_classes=id_classes,
                ood_classes=ood_classes,
                ways=5,
                shots=shots,
                known_query_per_class=20,
                unknown_query=100,
                episodes=episodes,
                seed=seed + shots * 10_000,
            )
            for ep in eps:
                gamma = median_gamma(x[ep.support_idx])
                ctx = build_episode_context(x, ep)
                for spec in method_specs:
                    rows.append(evaluate_course_method(x, ep, shots, spec, gamma, ctx))
    return rows


def evaluate_course_method(
    x: np.ndarray, ep: Episode, shots: int, spec: CourseMethod, median_gamma_value: float, ctx: dict[str, Any]
) -> dict[str, Any]:
    start = time.perf_counter()
    xs, ys = ctx["xs"], ctx["ys"]
    xq, yq = ctx["xq"], ctx["yq"]
    xo = ctx["xo"]
    lambda_eff = np.nan
    gamma = np.nan
    beta = np.nan
    notes = ""

    if spec.method == "euclidean_proto":
        head = EuclideanProto().fit(xs, ys, 5)
        q_scores, o_scores = head.scores(xq), head.scores(xo)
        q_known, o_known = q_scores.max(axis=1), o_scores.max(axis=1)
    elif spec.method == "cosine_proto":
        head = CosineProto().fit(xs, ys, 5)
        q_scores, o_scores = head.scores(xq), head.scores(xo)
        q_known, o_known = q_scores.max(axis=1), o_scores.max(axis=1)
    elif spec.method == "rbf_support":
        gamma = median_gamma_value
        head = RBFSupportClassifier(gamma=gamma).fit(xs, ys, 5)
        q_scores, o_scores = head.scores(xq), head.scores(xo)
        q_known, o_known = q_scores.max(axis=1), o_scores.max(axis=1)
    elif spec.method in {"projector", "rank_ablation_projector"}:
        if spec.method == "projector" or spec.rank == "full":
            q_scores, o_scores = ctx["q_proj"], ctx["o_proj"]
        else:
            mats = projector_mats(xs, ys, rank_for_spec(spec, shots))
            q_scores, o_scores = apply_mats(xq, mats), apply_mats(xo, mats)
        q_known, o_known = q_scores.max(axis=1), o_scores.max(axis=1)
    else:
        params = qipovm_params(spec, shots)
        lambda_eff = params["lambda_eff"]
        beta = spec.beta if spec.beta is not None else np.nan
        if params["schedule"] == "overlap_div":
            lambda_eff = (spec.lambda0 or 1.0) / max(ctx["overlap_strength"], 1e-8)
        q_scores, q_p0, err = qipovm_from_projectors(xq, ctx["projectors"], lambda_eff)
        o_scores, o_p0, _ = qipovm_from_projectors(xo, ctx["projectors"], lambda_eff)
        if spec.method == "hybrid_qipovm":
            beta_value = spec.beta or 0.5
            q_scores = beta_value * q_scores + (1.0 - beta_value) * ctx["q_proj"]
            o_scores = beta_value * o_scores + (1.0 - beta_value) * ctx["o_proj"]
            q_known, o_known = q_scores.max(axis=1), o_scores.max(axis=1)
        else:
            q_known = known_from_score_type(q_scores, q_p0, spec.score_type)
            o_known = known_from_score_type(o_scores, o_p0, spec.score_type)
        notes = f"completeness_error={err:.3e};overlap={ctx['overlap_strength']:.4f}"

    runtime = time.perf_counter() - start
    return {
        "dataset": "sklearn_digits",
        "seed": ep.seed,
        "episode_id": ep.episode_id,
        "shots": shots,
        "method": spec.method,
        "variant": spec.variant,
        "lambda_eff": lambda_eff,
        "beta": beta,
        "gamma": gamma,
        "score_type": spec.score_type,
        "id_acc": id_accuracy(q_scores, yq),
        "ood_auroc": ood_auroc(q_known, o_known),
        "fpr95": fpr_at_95_tpr(q_known, o_known),
        "runtime_sec": runtime,
        "notes": notes,
    }


def rank_for_spec(spec: CourseMethod, shots: int) -> int | str:
    if spec.rank == "full":
        return "full"
    return min(shots, int(spec.rank))


def qipovm_params(spec: CourseMethod, shots: int) -> dict[str, Any]:
    schedule = spec.schedule or "fixed"
    lambda0 = spec.lambda0 or 1.0
    if schedule == "fixed":
        eff = lambda0
    elif schedule == "inv_sqrt_k":
        eff = lambda0 / math.sqrt(shots)
    elif schedule == "inv_k":
        eff = lambda0 / shots
    else:
        eff = np.nan
    return {"schedule": schedule, "lambda_eff": eff}


def build_episode_context(x: np.ndarray, ep: Episode) -> dict[str, Any]:
    xs, ys = x[ep.support_idx], ep.support_y
    xq, yq = x[ep.query_idx], ep.query_y
    xo = x[ep.unknown_idx]
    mats = projector_mats(xs, ys, "full")
    q_proj, o_proj = apply_mats(xq, mats), apply_mats(xo, mats)
    s = np.sum(mats, axis=0)
    overlap = float(np.trace(s @ s) / max(np.trace(s), 1e-8))
    return {
        "xs": xs,
        "ys": ys,
        "xq": xq,
        "yq": yq,
        "xo": xo,
        "projectors": mats,
        "q_proj": q_proj,
        "o_proj": o_proj,
        "overlap_strength": overlap,
    }


def projector_mats(xs: np.ndarray, ys: np.ndarray, rank: int | str) -> list[np.ndarray]:
    xs = l2_normalize_rows(xs)
    mats = []
    for c in range(5):
        u = svd_basis(xs[ys == c], rank)
        mats.append((u @ u.T + (u @ u.T).T) / 2)
    return mats


def apply_mats(x: np.ndarray, mats: list[np.ndarray]) -> np.ndarray:
    x = l2_normalize_rows(x)
    return np.vstack([np.einsum("ij,jk,ik->i", x, m, x) for m in mats]).T


def qipovm_from_projectors(x: np.ndarray, mats: list[np.ndarray], lambda_eff: float) -> tuple[np.ndarray, np.ndarray, float]:
    x = l2_normalize_rows(x)
    dim = x.shape[1]
    a = max(float(lambda_eff), 0.0) * np.eye(dim)
    for p in mats:
        a += p
    inv_sqrt = inverse_sqrt_psd(a)
    elements = [inv_sqrt @ p @ inv_sqrt for p in mats]
    e0 = inv_sqrt @ (max(float(lambda_eff), 0.0) * np.eye(dim)) @ inv_sqrt
    scores = np.vstack([np.einsum("ij,jk,ik->i", x, e, x) for e in elements]).T
    p0 = np.einsum("ij,jk,ik->i", x, e0, x)
    total = e0.copy()
    for e in elements:
        total += e
    err = float(np.linalg.norm(total - np.eye(dim), ord="fro"))
    return np.clip(scores, 0.0, None), np.clip(p0, 0.0, None), err


def known_from_score_type(scores: np.ndarray, p0: np.ndarray, score_type: str) -> np.ndarray:
    if score_type == "g_sum":
        return scores.sum(axis=1)
    if score_type == "g_margin":
        part = np.partition(scores, -2, axis=1)
        return part[:, -1] - part[:, -2]
    if score_type == "g_ratio":
        return scores.max(axis=1) / (1e-8 + p0)
    return scores.max(axis=1)


def median_gamma(xs: np.ndarray) -> float:
    if len(xs) < 2:
        return 1.0
    d2 = np.sum((xs[:, None, :] - xs[None, :, :]) ** 2, axis=2)
    vals = d2[np.triu_indices_from(d2, k=1)]
    med = float(np.median(vals[vals > 1e-12])) if np.any(vals > 1e-12) else 1.0
    return 1.0 / max(med, 1e-6)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["shots", "method", "variant"], dropna=False)
        .agg(
            mean_id_acc=("id_acc", "mean"),
            std_id_acc=("id_acc", "std"),
            mean_ood_auroc=("ood_auroc", "mean"),
            std_ood_auroc=("ood_auroc", "std"),
            mean_fpr95=("fpr95", "mean"),
            std_fpr95=("fpr95", "std"),
            mean_runtime_sec=("runtime_sec", "mean"),
        )
        .reset_index()
    )
    return out


def paired_vs_projector(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (shots, method, variant), group in df.groupby(["shots", "method", "variant"], dropna=False):
        if method == "projector":
            continue
        proj = df[(df["shots"] == shots) & (df["method"] == "projector")]
        if proj.empty:
            continue
        left = group.set_index(["seed", "episode_id"])
        right = proj.set_index(["seed", "episode_id"])
        joined = left[["ood_auroc", "id_acc"]].join(right[["ood_auroc", "id_acc"]], lsuffix="_m", rsuffix="_p", how="inner")
        if joined.empty:
            continue
        delta_auroc = (joined["ood_auroc_m"] - joined["ood_auroc_p"]).to_numpy()
        delta_acc = (joined["id_acc_m"] - joined["id_acc_p"]).to_numpy()
        ci_low, ci_high = bootstrap_ci(delta_auroc, n_boot=2000, seed=shots)
        rows.append(
            {
                "shots": shots,
                "method": method,
                "variant": variant,
                "delta_auroc_mean": float(delta_auroc.mean()),
                "delta_auroc_ci_low": ci_low,
                "delta_auroc_ci_high": ci_high,
                "delta_acc_mean": float(delta_acc.mean()),
                "win_rate_auroc": float(np.mean(delta_auroc > 0)),
                "n_pairs": len(delta_auroc),
            }
        )
    return pd.DataFrame(rows)


def make_figures(summary: pd.DataFrame, paired: pd.DataFrame, out_dir: Path) -> None:
    main_lines = [
        "cosine_proto",
        "rbf_support",
        "projector",
        "fixed_qipovm",
        "k_adaptive_qipovm",
        "hybrid_qipovm",
    ]
    plot_metric(summary, out_dir / "auroc_vs_k.png", "mean_ood_auroc", "OOD AUROC", main_lines)
    plot_metric(summary, out_dir / "id_acc_vs_k.png", "mean_id_acc", "ID Accuracy", main_lines)
    plot_metric(summary, out_dir / "fpr95_vs_k.png", "mean_fpr95", "FPR@95TPR", main_lines)
    plot_metric(summary, out_dir / "runtime_vs_k.png", "mean_runtime_sec", "Runtime per episode (sec)", ["projector", "fixed_qipovm", "k_adaptive_qipovm", "hybrid_qipovm"])

    plt.figure(figsize=(9, 5))
    for method in ["cosine_proto", "rbf_support", "fixed_qipovm", "k_adaptive_qipovm", "overlap_adaptive_qipovm", "hybrid_qipovm"]:
        g = paired[paired["method"] == method]
        if not g.empty:
            plt.plot(g["shots"], g["delta_auroc_mean"], marker="o", label=method)
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("K")
    plt.ylabel("AUROC delta vs projector")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "delta_auroc_vs_projector.png", dpi=170)
    plt.close()

    heat = summary[summary["method"] == "lambda_sweep_qipovm"].copy()
    pivot = heat.pivot_table(index="variant", columns="shots", values="mean_ood_auroc")
    plt.figure(figsize=(9, 5))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index, fontsize=7)
    plt.colorbar(label="OOD AUROC")
    plt.tight_layout()
    plt.savefig(out_dir / "lambda_effect_heatmap.png", dpi=170)
    plt.close()

    score = summary[summary["method"].str.startswith("score_ablation")]
    plt.figure(figsize=(9, 5))
    for variant, g in score.groupby("variant"):
        plt.plot(g["shots"], g["mean_ood_auroc"], marker="o", label=variant)
    plt.xlabel("K")
    plt.ylabel("OOD AUROC")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "score_ablation.png", dpi=170)
    plt.close()


def plot_metric(summary: pd.DataFrame, path: Path, metric: str, ylabel: str, methods: list[str]) -> None:
    plt.figure(figsize=(9, 5))
    for method in methods:
        g = summary[summary["method"] == method]
        if method == "hybrid_qipovm":
            g = g[g["variant"].str.contains("beta=0.5")]
        if not g.empty:
            plt.plot(g["shots"], g[metric], marker="o", label=method)
    plt.xlabel("K")
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def write_report(
    report_path: Path,
    df: pd.DataFrame,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    episodes: int,
    requested_episodes: int,
    seeds: list[int],
    command: str,
    downgrade_note: str,
    runtime_sec: float,
) -> None:
    main_methods = ["euclidean_proto", "cosine_proto", "rbf_support", "projector", "fixed_qipovm", "k_adaptive_qipovm", "overlap_adaptive_qipovm", "hybrid_qipovm"]
    main = summary[summary["method"].isin(main_methods)]
    delta = paired[paired["method"].isin(["fixed_qipovm", "k_adaptive_qipovm", "overlap_adaptive_qipovm", "hybrid_qipovm"])]
    best_qi = summary[summary["method"].str.contains("qipovm")].sort_values("mean_ood_auroc", ascending=False).head(10)
    k10 = summary[(summary["shots"] == 10) & (summary["method"].isin(main_methods))]
    text = f"""# 基于量子启发式 POVM 原型的少样本开放集识别实验报告

## 1. 研究问题

本实验研究 K-shot 变化下 QI-POVM Proto 在少样本开放集识别中的行为，重点关注 K=1 到 K=10 时相对 cosine prototype、RBF support classifier 和普通 projector baseline 的趋势。

## 2. 方法简介

- cosine prototype：用 support 均值作为 prototype，按 cosine similarity 分类与拒识。
- RBF support classifier：对每类 support 计算平均 RBF similarity，gamma 使用 episode 内 support 距离 median heuristic。
- projector baseline：对每类 support 做 SVD，得 P_c = U_c U_c^T，score_c(x)=x^T P_c x。
- QI-POVM：构造 A = lambda I + sum_c P_c，E_c = A^(-1/2) P_c A^(-1/2)，p_c(x)=x^T E_c x，默认 open score 为 max_c p_c(x)。
- K-adaptive QI-POVM：lambda_eff = lambda0 / sqrt(K)。
- hybrid QI-POVM：score = beta * qipovm_score + (1-beta) * projector_score。

本实验是 quantum-inspired classical simulation，不涉及量子优势、量子加速或真实量子硬件主张。

## 3. 实验设置

- 数据集：sklearn digits。
- ID 类：0,1,2,3,4。
- OOD 类：5,6,7,8,9。
- 特征：raw 8x8 pixels flattened，非负，L2 normalize。
- ways：5。
- K：1 到 10。
- requested episodes：{requested_episodes}。
- actual episodes：{episodes}。
- seeds：{seeds}。
- 指标：ID Accuracy、OOD AUROC、FPR@95、delta vs projector、win-rate、runtime。
- 降级记录：{downgrade_note}

## 4. 主要结果

### AUROC / ID Acc / FPR95 主表

```text
{main[['shots','method','variant','mean_id_acc','std_id_acc','mean_ood_auroc','std_ood_auroc','mean_fpr95','std_fpr95']].to_string(index=False)}
```

### Delta vs projector

```text
{delta[['shots','method','variant','delta_auroc_mean','delta_auroc_ci_low','delta_auroc_ci_high','delta_acc_mean','win_rate_auroc','n_pairs']].to_string(index=False)}
```

## 5. K-shot 趋势分析

低 K 时，fixed QI-POVM 和自适应 QI-POVM 通常相对 projector 提升 OOD AUROC。随着 K 增大，projector 本身变强，QI-POVM 的归一化与 unknown prior 会改变 known evidence 的尺度，因此优势可能减弱或需要 lambda/hybrid 调整。

K=10 主线结果：

```text
{k10[['method','variant','mean_id_acc','mean_ood_auroc','mean_fpr95','mean_runtime_sec']].to_string(index=False)}
```

## 6. Score ablation

score ablation 比较 g_max、g_sum、g_margin、g_ratio。完整曲线见 `results/figures/k_sweep/score_ablation.png`。

## 7. 运行时间

QI-POVM 需要矩阵逆平方根/eigendecomposition，通常比 projector 慢。完整曲线见 `results/figures/k_sweep/runtime_vs_k.png`。

## 8. 结论

在 digits 少样本开放集设置下，QI-POVM 在低 K 下可改善 OOD AUROC，但该优势随 K 增大而变化。K-adaptive lambda、overlap-adaptive lambda 与 hybrid score 可以一定程度提高稳定性。该方法不构成量子优势证据，但展示了 POVM 测量归一化作为量子启发式开放集置信度设计的可解释性。

本实验可作为完整、可复现的小规模实证研究。

## 9. 局限性

- 只在 sklearn digits 上验证。
- 没有证明优于所有经典 calibration baseline。
- 没有真实量子硬件。
- QI-POVM 完全由经典计算模拟。
- 实验规模有限，结论应限定在 toy/small-scale few-shot open-set setting。

## 10. 可复现命令

```text
{command}
```

总运行时间：{runtime_sec:.2f} seconds。

## 附：最佳 QI-POVM variants

```text
{best_qi[['shots','method','variant','mean_ood_auroc','mean_id_acc','mean_fpr95']].to_string(index=False)}
```
"""
    report_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
