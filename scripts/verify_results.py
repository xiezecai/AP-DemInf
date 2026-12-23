"""Verify the public archive using only the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
checks = (root / "SHA256SUMS").read_text().splitlines()
for line in checks:
    expected, name = line.split("  ", 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {name}")

with (root / "rollouts.csv").open() as f:
    rows = list(csv.DictReader(f))
total = 0
for row in rows:
    path = root / row["relative_file"]
    result = json.loads(path.read_text())
    trials = result["trials"]
    count = sum(int(t["success"]) for t in trials)
    if (len(trials) != int(row["episodes"]) or count != int(row["successes"])
            or not math.isclose(count / len(trials), float(row["success_rate"]))
            or [t["episode"] for t in trials] != list(range(len(trials)))):
        raise ValueError(f"Trial mismatch: {path}")
    total += len(trials)
print(f"Verified {len(checks)} files, {len(rows)} evaluation records, {total} episodes.")
