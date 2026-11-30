"""Run with mpiexec -n P python -m scripts.check."""

import numpy as np
from mpi4py import MPI

from src.problem import reference, scatter_rows
from src.solver import VERSIONS, solve


def main():
    comm = MPI.COMM_WORLD
    a = np.array([[1., 0.], [0., 1.], [1., 1.]])
    b = np.array([1., 2., 4.])
    cases = [
        ("uneven", a, b, 0., 1e-12, [4/3, 7/3]),
        ("ridge", a, b, 1., 1e-12, [9/8, 13/8]),
        ("zero", a, np.zeros(3), 0., 0., [0., 0.]),
        ("initial-stop", a, b, 0., 100., [0., 0.]),
        ("rank-one", np.array([[1., 2.], [2., 4.]]),
         np.array([1., 2.]), 0., 1e-12, [0.2, 0.4]),
    ]
    for name, matrix, rhs, alpha, eps, expected in cases:
        local_a, local_b = scatter_rows(comm, matrix, rhs)
        for version in VERSIONS:
            result = solve(comm, local_a, local_b, version, alpha, eps)
            valid = True
            if comm.rank == 0:
                valid = np.allclose(result.x, expected, atol=1e-12, rtol=0)
                if name in ("zero", "initial-stop"):
                    valid = valid and result.steps == 0
                if name != "initial-stop":
                    valid = valid and np.allclose(
                        result.x, reference(matrix, rhs, alpha), atol=1e-12,
                        rtol=0)
            if not comm.bcast(valid):
                raise AssertionError(f"{name}, {version}: incorrect result")
        if comm.rank == 0:
            print(f"OK {name}, p={comm.size}, both versions")


if __name__ == "__main__":
    main()
