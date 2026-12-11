"""Prueba el inicio del entorno de cilC sin ejecutar la simulación."""

import importlib
import os
import sys


def load(module):
    rank = os.environ.get("PMI_RANK", os.environ.get("PMIX_RANK", "?"))
    print(f"Proceso {rank}: cargando {module}", flush=True)
    return importlib.import_module(module)


def check_mpi(mpi):
    comm = mpi.COMM_WORLD
    expected = int(os.environ["SLURM_NTASKS"])
    if comm.size != expected:
        raise RuntimeError(f"MPI inició {comm.size} procesos y Slurm solicitó {expected}.")
    total = comm.allreduce(comm.rank + 1, op=mpi.SUM)
    if total != expected * (expected + 1) // 2:
        raise RuntimeError(f"La reducción MPI devolvió un valor inesperado: {total}.")
    if comm.rank == 0:
        print(f"Comunicación MPI correcta con {comm.size} procesos.", flush=True)


def check_cilc_imports():
    # Respeta el orden de las dependencias externas al inicio de cilC.
    for module in ("gmsh", "numpy", "ufl", "adios4dolfinx"):
        load(module)
    mpi = load("mpi4py.MPI")
    for module in ("petsc4py.PETSc", "basix.ufl", "dolfinx.geometry",
                   "dolfinx.io.gmsh", "dolfinx.fem", "dolfinx.fem.petsc"):
        load(module)
    load("matplotlib").use("Agg")
    load("matplotlib.pyplot")
    check_mpi(mpi)


if __name__ == "__main__":
    if sys.argv[1] == "mpi":
        check_mpi(load("mpi4py.MPI"))
    elif sys.argv[1] == "cilc":
        check_cilc_imports()
    else:
        raise SystemExit("Usa mpi o cilc.")
