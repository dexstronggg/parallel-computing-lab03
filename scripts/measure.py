"""MPI worker for the strong-scaling, stopping and regularization runs."""

import csv
import sys

import numpy as np
from mpi4py import MPI

from src.problem import read_root, reference, scatter_rows
from src.solver import VERSIONS, solve


def noisy_problem():
    rng = np.random.default_rng(3203)
    u, _ = np.linalg.qr(rng.normal(size=(80, 24)))
    v, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    singular = np.repeat([1., 0.2, 0.04, 0.001], 6)
    a = (u * singular) @ v.T
    truth = v @ np.repeat([1., 1., 1., 0.1], 6)
    b = a @ truth + 0.004 * u[:, -1]
    return a, b, truth


def main():
    experiment, destination = sys.argv[1:]
    comm = MPI.COMM_WORLD
    root = comm.rank == 0
    truth = None
    if experiment == "ridge":
        a, b, truth = noisy_problem() if root else (None, None, None)
        params = [(alpha, 1e-12) for alpha in (0., 1e-6, 1e-5, 1e-4, 1e-2)]
    else:
        a, b = read_root(comm, "data")
        epsilons = (0.,) if experiment == "scaling" else (0., 1e-2, 1e-5, 1e-8)
        params = [(0., eps) for eps in epsilons]
    local_a, local_b = scatter_rows(comm, a, b)
    refs = {}
    if root:
        for alpha in dict(params):
            refs[alpha] = reference(a, b, alpha)
    runs = [(version, alpha, eps) for alpha, eps in params
            for version in VERSIONS]
    rows = []
    for trial in range(6):
        shift = trial % len(runs)
        for version, alpha, eps in runs[shift:] + runs[:shift]:
            res = solve(comm, local_a, local_b, version, alpha, eps)
            if root:
                ref = refs[alpha]
                delta = a @ res.x - b
                rel = np.linalg.norm(res.x - ref) / np.linalg.norm(ref)
                valid = np.isfinite(rel)
                if experiment != "stop" or eps == 0:
                    valid = valid and rel < 1e-6
                if experiment == "scaling":
                    valid = valid and res.steps == a.shape[1]
                if trial:
                    rows.append(dict(experiment=experiment, version=version,
                                     p=comm.size, alpha=alpha, epsilon=eps,
                                     trial=trial, steps=res.steps,
                                     seconds=res.seconds,
                                     relative_to_lstsq=rel,
                                     data_norm=np.linalg.norm(delta),
                                     normal_norm=np.linalg.norm(
                                         a.T @ delta + alpha * res.x),
                                     recursive_norm=res.residual,
                                     relative_to_truth="" if truth is None else
                                     np.linalg.norm(res.x - truth) /
                                     np.linalg.norm(truth)))
            if not comm.bcast(valid if root else None):
                raise AssertionError(f"Reference check failed for {version}")
    if root:
        with open(destination, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
