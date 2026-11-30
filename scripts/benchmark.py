"""Recreate both CSV files and the scaling figure from the project root."""

import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    raw = []
    with TemporaryDirectory() as tmp:
        for experiment, counts in (("scaling", (1, 2, 4, 8)),
                                   ("stop", (4,)), ("ridge", (4,))):
            for p in counts:
                path = Path(tmp) / f"{experiment}-{p}.csv"
                subprocess.run(["mpiexec", "-n", str(p), sys.executable, "-m",
                                "scripts.measure", experiment, str(path)],
                               check=True, env=env, timeout=300)
                with path.open(newline="") as handle:
                    raw.extend(csv.DictReader(handle))
    summary = []
    counts = (1, 2, 4, 8)
    for version in ("full", "replicated"):
        times = {}
        for p in counts:
            values = [float(r["seconds"]) for r in raw
                      if r["experiment"] == "scaling" and
                      r["version"] == version and int(r["p"]) == p]
            times[p] = median(values)
            speed = times[1] / times[p]
            summary.append(dict(version=version, p=p, median_ms=times[p]*1000,
                                min_ms=min(values)*1000,
                                max_ms=max(values)*1000,
                                speedup=speed, efficiency=speed/p))

    out = Path("report")
    out.mkdir(exist_ok=True)
    write_csv(out / "measurements.csv", raw)
    write_csv(out / "scaling.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, metric, ideal, title in zip(
            axes, ("speedup", "efficiency"), (counts, [1]*4),
            ("Ускорение, раз", "Эффективность, доля")):
        ax.plot(counts, ideal, "--", color="0.6", label="Идеал")
        for version, label in (("full", "3-1, полная"),
                               ("replicated", "3-2, упрощённая")):
            values = [r[metric] for r in summary if r["version"] == version]
            ax.plot(counts, values, marker="o", label=label)
        ax.set(xlabel="Число процессов", ylabel=title, xticks=counts,
               ylim=(0, None))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(out / "scaling.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
