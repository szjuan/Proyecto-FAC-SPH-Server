#!/bin/bash
#SBATCH --job-name=cilB_Q2Q1_m4_C1_16
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=3-00:00:00
#SBATCH --mem=32G
#SBATCH --output=cilB_Q2Q1_m4_C1_16_%j.log
# Cilindro B: Q2Q1 malla 4 CON el termino viscoso, pero C1 = 16 (en vez de 4).
# Uso (desde la carpeta cilindro en /zine/HPC02S1/facrom/<usuario>/):
#   sbatch cilB_Q2Q1_m4_C1_16.sh
# Resultados: carpeta results_cilB_Q2Q1_m4_C1_16_job<ID>/ y el log cilB_Q2Q1_m4_C1_16_<ID>.log

set -e -o pipefail

# Inicializa Conda y selecciona los ejecutables del entorno compartido.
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

# Los nodos de computo no ven /home: caches en la carpeta de trabajo
export XDG_CACHE_HOME="$SLURM_SUBMIT_DIR/.cache"
export XDG_CONFIG_HOME="$SLURM_SUBMIT_DIR/.config"
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/.cache/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$MPLCONFIGDIR"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
echo "Trabajo $SLURM_JOB_ID (cilB_Q2Q1_m4_C1_16) en $(hostname), $SLURM_NTASKS procesos MPI"
echo "Ambiente: $CONDA_PREFIX"
echo "Lanzador MPI: $mpi_launcher"
exec "$mpi_launcher" -n "$SLURM_NTASKS" "$python_bin" -u cilB_Q2Q1_m4_C1_16.py "$@"
