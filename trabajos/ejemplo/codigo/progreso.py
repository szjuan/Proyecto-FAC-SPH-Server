"""Genera salida incremental para probar los dos logs del trabajo."""

import sys
from time import sleep


for step in range(1, 6):
    print(f"Paso {step}/5", flush=True)
    if step == 3:
        print("Mensaje de prueba en stderr", file=sys.stderr, flush=True)
    sleep(2)
