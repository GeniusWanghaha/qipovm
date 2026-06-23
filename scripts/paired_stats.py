from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.metrics.statistics import all_main_comparisons, strongest_baseline_stats
from src.utils.io import read_many_csv
from src.utils.manifest import RunManifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    manifest = RunManifest(command="python scripts/paired_stats.py", config={"input": args.input})
    try:
        df = read_many_csv(args.input)
        if df.empty:
            raise SystemExit("No CSV inputs found for paired stats.")
        stats = all_main_comparisons(df)
        strongest = strongest_baseline_stats(df)
        if not strongest.empty:
            stats = pd.concat([stats, strongest], ignore_index=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        stats.to_csv(args.out, index=False)
        write_stats_report(stats, "results/reports/stats_report.md")
        manifest.output_files = [args.out, "results/reports/stats_report.md"]
        manifest.success = True
    except Exception:
        manifest.fail()
        raise
    finally:
        manifest.output_files.append(manifest.save())


def write_stats_report(stats: pd.DataFrame, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Statistics Report\n\n")
        f.write("Paired tests are episode-level, grouped by dataset and shot.\n\n")
        f.write("```text\n")
        f.write(stats.to_string(index=False) if not stats.empty else "No paired stats available.")
        f.write("\n```\n")


if __name__ == "__main__":
    main()
