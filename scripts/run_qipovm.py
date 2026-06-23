from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import run_methods, summarize
from src.utils.io import read_yaml
from src.utils.manifest import RunManifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_yaml(args.config)
    baselines = glob.glob(f"results/raw/baselines_{config['dataset']}_*.csv")
    if not baselines and not Path("results/raw/smoke_digits_episode_results.csv").exists():
        raise SystemExit("Baseline CSV missing. Run baselines before QI-POVM.")
    ts = time.strftime("%Y%m%d_%H%M%S")
    qcfg = config.get("qipovm", {})
    # Fixed validation-selected default for smoke. Full sweeps are reported in ablations.
    params = {"lambda_prior": 0.1, "rank": "full", "score": qcfg.get("score", "g_max")}
    manifest = RunManifest(
        command=f"python scripts/run_qipovm.py --config {args.config}",
        config={**config, "selected_qipovm": params},
        seeds=[2026 + int(s) for s in config["shots"]],
    )
    try:
        df = run_methods(config, ["qipovm"], {"qipovm": params})
        raw_path = f"results/raw/qipovm_{config['dataset']}_{ts}.csv"
        summary_path = f"results/summaries/qipovm_{config['dataset']}_{ts}.csv"
        df.to_csv(raw_path, index=False)
        summarize(df).to_csv(summary_path, index=False)
        manifest.output_files = [raw_path, summary_path]
        manifest.success = True
    except Exception:
        manifest.fail()
        raise
    finally:
        manifest.output_files.append(manifest.save())


if __name__ == "__main__":
    main()
