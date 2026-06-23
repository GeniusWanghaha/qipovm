from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import BASELINE_METHODS, run_methods, summarize
from src.utils.io import read_yaml
from src.utils.manifest import RunManifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_yaml(args.config)
    ts = time.strftime("%Y%m%d_%H%M%S")
    manifest = RunManifest(
        command=f"python scripts/run_baselines.py --config {args.config}",
        config=config,
        seeds=[2026 + int(s) for s in config["shots"]],
    )
    try:
        methods = [m for m in config.get("methods", BASELINE_METHODS) if m in BASELINE_METHODS]
        df = run_methods(config, methods)
        raw_path = f"results/raw/baselines_{config['dataset']}_{ts}.csv"
        summary_path = f"results/summaries/baselines_{config['dataset']}_{ts}.csv"
        df.to_csv(raw_path, index=False)
        summarize(df).to_csv(summary_path, index=False)
        write_bottleneck_report(summary_path, "results/reports/bottleneck_report.md")
        manifest.output_files = [raw_path, summary_path, "results/reports/bottleneck_report.md"]
        manifest.success = True
    except Exception:
        manifest.fail()
        raise
    finally:
        manifest.output_files.append(manifest.save())


def write_bottleneck_report(summary_path: str, out_path: str) -> None:
    import pandas as pd
    from pathlib import Path

    summary = pd.read_csv(summary_path)
    key = summary[summary["method"].isin(["euclidean", "cosine", "projector"])]
    pivot = key.pivot_table(index=["shots"], columns="method", values=["id_acc_mean", "ood_auroc_mean"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Bottleneck Report\n\n")
        f.write("This report is generated before QI-POVM runs.\n\n")
        f.write("## Prototype vs projector by shot\n\n```text\n")
        f.write(pivot.to_string())
        f.write("\n```\n\n")
        f.write("If projector is already strongest, QI-POVM must show benefit beyond support subspace scoring and ordinary quadratic heads.\n\n")
        f.write("Smoke digits uses far-OOD classes 5-9 versus known 0-4, so hard near-OOD failure is not fully tested here.\n")


if __name__ == "__main__":
    main()
