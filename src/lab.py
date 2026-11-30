from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .problem import read_root, reference, scatter_rows
from .solver import VERSIONS, solve


def main():
    parser = ArgumentParser()
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--alpha", type=float, default=0)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output", type=Path, default=Path("solution.dat"))
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    a, b = read_root(comm, args.data)
    local_a, local_b = scatter_rows(comm, a, b)
    result = solve(comm, local_a, local_b, args.version, args.alpha,
                   args.epsilon, args.max_steps)
    if comm.rank == 0:
        exact = reference(a, b, args.alpha)
        np.savetxt(args.output, result.x, fmt="%.17g")
        print(f"steps={result.steps} kernel_s={result.seconds:.8f} "
              f"normal_residual={result.residual:.6e} "
              f"data_residual={np.linalg.norm(a @ result.x - b):.6e} "
              f"distance_to_lstsq={np.linalg.norm(result.x - exact):.6e}")


if __name__ == "__main__":
    main()
