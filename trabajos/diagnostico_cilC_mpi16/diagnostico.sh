#!/bin/bash
#SBATCH --job-name=diagnostico_cilC_mpi16
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=00:05:00
#SBATCH --mem=8G

set -e -o pipefail

conda_root="${FAC_HPC_CONDA_ROOT:-/zine/HPC02S1/miniconda3}"
env_path="$conda_root/envs/jas_fenicsx"
source "$conda_root/etc/profile.d/conda.sh"
conda activate "$env_path"

mpi="$env_path/bin/mpirun"
python="$env_path/bin/python"
if [[ ! -x "$mpi" || ! -x "$python" ]]; then
    printf 'Faltan mpirun o Python ejecutables en %s/bin\n' "$env_path" >&2
    exit 1
fi

cd "$SLURM_SUBMIT_DIR"
export XDG_CACHE_HOME="$PWD/.cache"
export XDG_CONFIG_HOME="$PWD/.config"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export OMP_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR" "$XDG_CONFIG_HOME"

printf 'Trabajo %s en %s, %s procesos solicitados\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURM_NTASKS"
printf 'Entorno: %s\nLanzador: %s\nPython: %s\n' "$CONDA_PREFIX" "$mpi" "$python"

run_check() {
    local label=$1
    shift
    printf '\n[INICIO] %s\n' "$label"
    if "$@"; then
        printf '[OK] %s\n' "$label"
    else
        local status=$?
        printf '[FALLO] %s (código %s)\n' "$label" "$status" >&2
        return "$status"
    fi
}

run_check "Versión del lanzador" "$mpi" --version
run_check "Lanzamiento de 16 procesos sin Python" "$mpi" -n "$SLURM_NTASKS" hostname
run_check "Python, mpi4py y comunicación MPI" \
    "$mpi" -n "$SLURM_NTASKS" "$python" -X faulthandler -u diagnostico.py mpi
run_check "Importaciones iniciales de cilC" \
    "$mpi" -n "$SLURM_NTASKS" "$python" -X faulthandler -u diagnostico.py cilc
