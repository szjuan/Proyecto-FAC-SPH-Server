#!/bin/bash
#SBATCH --job-name=ejemplo_gui
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:02:00

set -euo pipefail
python3 -u codigo/progreso.py
