from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import run_methods, summarize
from src.metrics.statistics import paired_stats
from src.utils.io import ensure_dirs
from src.utils.manifest import RunManifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--out_prefix", default="results/raw/smoke_digits")
    args = parser.parse_args()
    config = {
        "dataset": "smoke_digits",
        "ways": 5,
        "shots": [1, 3, 5, 10],
        "known_query_per_class": 20,
        "unknown_query": 100,
        "episodes": args.episodes,
        "id_classes": [0, 1, 2, 3, 4],
        "ood_classes": [5, 6, 7, 8, 9],
        "feature_dim": 64,
    }
    manifest = RunManifest(
        command="python scripts/smoke_digits_qipovm.py --episodes "
        f"{args.episodes} --out_prefix {args.out_prefix}",
        config=config,
        seeds=[2026 + s for s in config["shots"]],
    )
    try:
        methods = ["random", "euclidean", "cosine", "fidelity", "rbf", "projector", "qipovm"]
        df = run_methods(config, methods)
        raw_path = "results/raw/smoke_digits_episode_results.csv"
        summary_path = "results/summaries/smoke_digits_summary.csv"
        stats_path = "results/summaries/smoke_digits_paired_stats.csv"
        report_path = "results/reports/smoke_report.md"
        ensure_dirs("results/raw", "results/summaries", "results/reports")
        df.to_csv(raw_path, index=False)
        summary = summarize(df)
        summary.to_csv(summary_path, index=False)
        stats = paired_stats(df, "qipovm", "cosine")
        stats = stats._append(paired_stats(df, "qipovm", "projector"), ignore_index=True)
        stats.to_csv(stats_path, index=False)
        write_smoke_report(summary, stats, report_path)
        manifest.output_files = [raw_path, summary_path, stats_path, report_path]
        manifest.success = True
    except Exception:
        manifest.fail()
        raise
    finally:
        manifest.output_files.append(manifest.save())
    return 0


def write_smoke_report(summary, stats, path: str) -> None:
    q = summary[summary["method"] == "qipovm"][["shots", "id_acc_mean", "ood_auroc_mean"]]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Smoke Digits Report\n\n")
        f.write("Features: raw 8x8 pixels, nonnegative, L2-normalized. Seeds: 2026 + shot.\n\n")
        f.write("## QI-POVM summary\n\n")
        f.write("```text\n")
        f.write(q.to_string(index=False))
        f.write("\n```")
        f.write("\n\n## Paired stats\n\n")
        f.write("```text\n")
        f.write(stats.to_string(index=False))
        f.write("\n```")
        f.write("\n\nSanity diagnostics are based on real episode-level outputs.\n")


if __name__ == "__main__":
    sys.exit(main())
