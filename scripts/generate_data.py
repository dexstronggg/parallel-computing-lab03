"""Recreate the main text fixture. Dimensions in in.dat are N, M."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def main():
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    rng = np.random.default_rng(3103)
    m, n = 1003, 501
    scale = 1 + np.arange(n) % 8
    a = rng.integers(-3, 4, (m, n)) * scale
    truth = np.sin(np.arange(n) / 17)
    b = a @ truth + rng.normal(0, 1e-3, m)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "in.dat").write_text(f"{n}\n{m}\n")
    np.savetxt(args.out / "AData.dat", a, fmt="%d")
    np.savetxt(args.out / "bData.dat", b, fmt="%.17g")


if __name__ == "__main__":
    main()
