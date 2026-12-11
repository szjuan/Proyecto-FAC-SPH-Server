#!/bin/bash
#SBATCH --job-name=dolfinx_test
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH -o dolfin_test%j.out
#SBATCH -e dolfin_test%j.err

# Si el cluster lo exige, agregue la particion (ver "sinfo"), por ejemplo:
# #SBATCH --partition=<nombre de la particion>

# Envie este trabajo desde la carpeta compartida.
# Los nodos de computo no ven /home.

set -e -o pipefail

# Usa el mismo entorno compartido que se validó con cuatro procesos MPI.
conda_root="${FAC_HPC_CONDA_ROOT:-/zine/HPC02S1/miniconda3}"
conda_init="$conda_root/etc/profile.d/conda.sh"
conda_env="$conda_root/envs/jas_fenicsx"
if [[ ! -r "$conda_init" ]]; then
    printf 'No se puede leer la inicialización de Conda: %s\n' "$conda_init" >&2
    exit 1
fi
source "$conda_init"
if ! conda activate "$conda_env"; then
    printf 'No se pudo activar el entorno de DOLFINx: %s\n' "$conda_env" >&2
    exit 1
fi

mpi_launcher="$conda_env/bin/mpirun"
python_bin="$conda_env/bin/python"
if [[ ! -x "$mpi_launcher" || ! -x "$python_bin" ]]; then
    printf 'Faltan mpirun o Python ejecutables en %s/bin\n' "$conda_env" >&2
    exit 1
fi

# Guarde las caches y la configuracion fuera de /home.
export XDG_CACHE_HOME="$SLURM_SUBMIT_DIR/.cache"
export XDG_CONFIG_HOME="$SLURM_SUBMIT_DIR/.config"
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/.cache/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$MPLCONFIGDIR"

export OMP_NUM_THREADS=1
export HPC_TEST_OUTPUT_DIR="$SLURM_SUBMIT_DIR/resultados/$SLURM_JOB_ID/hpc_test_output"

cd "$SLURM_SUBMIT_DIR"
echo "Trabajo $SLURM_JOB_ID en $(hostname), $SLURM_NTASKS procesos MPI"
echo "Ambiente: $CONDA_PREFIX"
echo "Lanzador MPI: $mpi_launcher"
exec "$mpi_launcher" -n "$SLURM_NTASKS" "$python_bin" -u test_dolfinx_hpc.py
