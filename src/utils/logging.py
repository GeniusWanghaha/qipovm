from pathlib import Path


def append_failure(message: str, path: str = "results/reports/failure_log.md") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(message.rstrip() + "\n\n")

