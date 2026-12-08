"""Run the four Locust concurrency points and collect latency percentiles."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "lab10" / "results" / "locust"


def aggregated_stats(csv_path: Path) -> dict[str, str]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next((item for item in rows if item.get("Name", "").lower() == "aggregated"), rows[-1])
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", default="5s")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for users in (1, 10, 50, 100):
        prefix = OUT / f"users_{users}"
        command = [sys.executable, "-m", "locust", "-f", str(REPO / "lab10" / "locustfile.py"),
                   "--headless", "--only-summary", "-u", str(users), "-r", str(users), "-t", args.duration,
                   "--host", args.host, "--csv", str(prefix)]
        subprocess.run(command, cwd=REPO, check=True)
        stats = aggregated_stats(Path(f"{prefix}_stats.csv"))
        rows.append({"concurrency": users, "requests": int(stats.get("Request Count", 0)),
                     "failures": int(stats.get("Failure Count", 0)), "mean_ms": float(stats.get("Average Response Time", 0)),
                     "p50_ms": float(stats.get("50%", 0)), "p95_ms": float(stats.get("95%", 0)),
                     "p99_ms": float(stats.get("99%", 0)), "requests_per_second": float(stats.get("Requests/s", 0))})
    report = {"target": args.host, "duration_per_point": args.duration, "results": rows}
    (OUT / "load_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT / "load_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
