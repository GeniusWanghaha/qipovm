from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.evaluation import run_methods, summarize
from src.utils.io import read_yaml
from src.utils.manifest import RunManifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_yaml(args.config)
    ts = time.strftime("%Y%m%d_%H%M%S")
    # Keep ablations tractable while covering required mechanisms on real episodes.
    ablation_episodes = min(int(config["episodes"]), 100)
    variants = [
        ("qipovm_no_povm_norm", {"lambda_prior": 0.1, "rank": "full", "normalize": False}),
        ("qipovm_lambda_0", {"lambda_prior": 0.0, "rank": "full"}),
        ("qipovm_lambda_0.001", {"lambda_prior": 0.001, "rank": "full"}),
        ("qipovm_lambda_0.03", {"lambda_prior": 0.03, "rank": "full"}),
        ("qipovm_lambda_1", {"lambda_prior": 1.0, "rank": "full"}),
        ("qipovm_rank_1", {"lambda_prior": 0.1, "rank": 1}),
        ("qipovm_rank_3", {"lambda_prior": 0.1, "rank": 3}),
        ("qipovm_g_sum", {"lambda_prior": 0.1, "rank": "full", "score": "g_sum"}),
        ("qipovm_random_subspace", {"lambda_prior": 0.1, "rank": "full", "random_subspace": True}),
        ("qipovm_random_povm", {"lambda_prior": 0.1, "rank": "full", "random_povm": True}),
    ]
    manifest = RunManifest(
        command=f"python scripts/run_ablations.py --config {args.config}",
        config={**config, "ablation_episodes": ablation_episodes},
        seeds=[2026 + int(s) for s in config["shots"]],
    )
    try:
        frames = []
        for name, params in variants:
            df = run_methods(config, ["qipovm"], {"qipovm": params}, episodes_override=ablation_episodes)
            df["method"] = name
            frames.append(df)
        out = pd.concat(frames, ignore_index=True)
        raw_path = f"results/raw/ablations_{config['dataset']}_{ts}.csv"
        summary_path = "results/summaries/ablation_summary.csv"
        report_path = "results/reports/ablation_report.md"
        out.to_csv(raw_path, index=False)
        summary = summarize(out)
        summary.to_csv(summary_path, index=False)
        write_ablation_report(summary, report_path)
        manifest.output_files = [raw_path, summary_path, report_path]
        manifest.success = True
    except Exception:
        manifest.fail()
        raise
    finally:
        manifest.output_files.append(manifest.save())


def write_ablation_report(summary: pd.DataFrame, path: str) -> None:
    cols = ["shots", "method", "ood_auroc_mean", "id_acc_mean", "fpr95_mean"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Ablation Report\n\n")
        f.write("Ablations are run on real smoke digits episodes with a capped episode count for runtime.\n\n")
        f.write("```text\n")
        f.write(summary[cols].to_string(index=False))
        f.write("\n```\n\n")
        f.write("Interpretation must compare no-normalization, lambda, rank, score choice, random subspace, and random POVM variants before attributing gains to the quantum-inspired POVM construction.\n")


if __name__ == "__main__":
    main()
