from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.io import write_json


def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "not-a-git-repo"


def package_versions() -> dict[str, str]:
    names = ["numpy", "pandas", "scipy", "sklearn", "torch", "torchvision"]
    versions: dict[str, str] = {}
    for name in names:
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            versions[name] = f"unavailable: {exc}"
    return versions


@dataclass
class RunManifest:
    command: str
    config: dict[str, Any] = field(default_factory=dict)
    seeds: list[int] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)
    run_id: str | None = None
    start_time: float = field(default_factory=time.time)
    success: bool = False
    error_traceback: str | None = None

    def __post_init__(self) -> None:
        if self.run_id is None:
            self.run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + stable_hash(
                {"command": self.command, "config": self.config}
            )

    @property
    def config_hash(self) -> str:
        return stable_hash(self.config)

    def fail(self) -> None:
        self.success = False
        self.error_traceback = traceback.format_exc()

    def save(self, path: str | Path | None = None) -> str:
        end_time = time.time()
        data = {
            "run_id": self.run_id,
            "command": self.command,
            "git_commit": git_commit(),
            "python_version": sys.version,
            "package_versions": package_versions(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "gpu": _gpu_info(),
            "random_seeds": self.seeds,
            "dataset_checksum": "not-computed",
            "config_hash": self.config_hash,
            "start_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.start_time)),
            "end_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_time)),
            "duration_sec": end_time - self.start_time,
            "success": self.success,
            "error_traceback": self.error_traceback,
            "output_files": self.output_files,
        }
        out = Path(path or f"results/manifests/{self.run_id}.json")
        write_json(out, data)
        return str(out)


def _gpu_info() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "cuda-unavailable"
    except Exception as exc:
        return f"torch-unavailable: {exc}"

