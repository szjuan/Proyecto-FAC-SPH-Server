# Trabajos FAC en el HPC desde VS Code

La aplicación de escritorio prepara los archivos en `trabajos/<nombre>/`, envía cada trabajo a Slurm por SSH y descarga sus resultados y logs en `resultados/<nombre>/`.

## Abrir la GUI

Abre esta carpeta en VS Code y usa una terminal integrada de macOS o Linux con Python 3.10 o superior y OpenSSH. En esta Mac ya está instalado PyQt6 para `python3`.

```bash
python3 -m hpc_gui
```

También puedes abrir `hpc_gui/__main__.py` en VS Code y pulsar **Run Python File**.

Para preparar el proyecto en otro equipo, crea un entorno local e instala sus dependencias.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m hpc_gui
```

## Enviar y seguir una prueba

1. Revisa **Host o alias SSH**, **Usuario** y **Raíz remota**. La raíz debe existir en el clúster y tu usuario debe poder escribir en ella. Puedes usar un alias de `~/.ssh/config` si necesitas un puerto, una llave o un salto SSH específicos.
2. Pulsa **Conectar por SSH**. Las solicitudes de OpenSSH aparecen en **Terminal de conexión SSH**, dentro de la ventana. Escribe la respuesta en el campo inferior y pulsa **Enter** o **Responder**. El campo oculta la contraseña y se limpia al enviarla. La GUI conserva el perfil y reutiliza la sesión SSH mientras está disponible. Si la sesión vence o cambia la red, vuelve a conectar con el mismo perfil para retomar el seguimiento.
3. En **Preparar y enviar tareas**, pulsa **Añadir archivos .sh y .py**. La GUI propone el nombre del primer `.py` sin extensión y puedes editarlo antes del envío. Los archivos se guardan en `trabajos/<nombre>/`. Si hay un solo `.sh`, lo selecciona automáticamente para Slurm. Usa **Nueva tarea** para preparar otro grupo de archivos.
4. Pulsa **Enviar tareas listas**. La GUI envía cada tarea por separado, con su propia carpeta `<raíz remota>/<nombre>/` y su ID de Slurm. Si un envío falla, puedes seleccionar esa tarea para ver el mensaje. Cada tarea necesita un nombre distinto.
5. En **Seguir resultados**, selecciona un trabajo para ver **Salida estándar** y **Errores**. La GUI consulta los logs aproximadamente cada tres segundos. **Estado de Slurm** consulta `sacct` y `sstat` cada 120 segundos con hora de Bogotá para los trabajos del perfil. `sstat` informa de los pasos activos y puede quedar vacío si todos terminaron. Slurm puede tardar en reflejar cambios en `sacct`.
6. Cuando Slurm confirme un estado final, la GUI descarga los resultados y los logs `slurm-<ID>.out` y `slurm-<ID>.err` a `resultados/<nombre>/`. Conserva las subcarpetas en las que el script escribió los archivos. **Descargar resultados** permite reintentar la descarga. Si el trabajo terminó mientras la GUI estaba cerrada, la descarga se inicia al volver a conectar con el mismo perfil.

La lista de **Preparar y enviar tareas** se actualiza cada 120 segundos y muestra los trabajos registrados por la GUI y los que estén en la cola de Slurm del usuario conectado, incluidos los enviados desde una terminal. El chulito verde indica completado, el punto amarillo indica en cola o en proceso y la cruz roja indica un fallo u otro estado final distinto de completado.

En **Cola de Slurm (squeue)** puedes ver la salida del comando `squeue` para el usuario conectado. La pestaña consulta la cola cada vez que la abres. **Actualizar cola** vuelve a consultar sin salir de la pestaña.

**Eliminar archivos locales** mueve a la papelera `trabajos/<nombre>/` y retira la tarea de la lista de preparación. Se habilita para borradores preparados sin enviar, trabajos terminados con resultados descargados y trabajos cuya carpeta remota ya se borró. Los resultados descargados siguen disponibles en `resultados/<nombre>/` y el trabajo registrado se puede consultar en **Seguir resultados**.

**Cancelar en Slurm** pide confirmación y detiene el trabajo activo seleccionado. **Borrar archivos del servidor** pide una confirmación aparte y elimina la carpeta remota de un trabajo registrado por la GUI, una vez que Slurm confirma que terminó y el comprobante de la carpeta coincide con su ID. Su fila queda marcada con un círculo azul con un signo menos y la etiqueta **Borrado del servidor**. Para repetir el trabajo, usa un nombre nuevo.

Si el envío perdió la conexión y la GUI no recibió el ID, reconecta, escribe el mismo nombre y pulsa **Recuperar ID**. La aplicación buscará el comprobante guardado justo después de `sbatch`. Si el comprobante falta, revisa la carpeta y el historial de Slurm antes de reenviar, ya que una interrupción justo después de aceptar el trabajo puede dejar el comprobante sin escribir.

## Añadir carpetas de trabajo

Cada carpeta debe tener un script de envío y puede tener el código Python y los scripts auxiliares en subcarpetas. Por ejemplo, en `trabajos/ejemplo/`:

```text
ejecutar.sh
codigo/
  progreso.py
```

Para preparar una copia del ejemplo, escribe un nombre nuevo y añade directamente `trabajos/ejemplo/ejecutar.sh` y `trabajos/ejemplo/codigo/progreso.py`. El ejemplo genera cinco mensajes de progreso y un mensaje en stderr. Los scripts `.sh` se convierten a finales de línea LF durante la subida.

- Define los recursos, la partición y el entorno del HPC en las directivas y los comandos de tu `.sh`. La GUI fija el directorio de ejecución y las rutas de stdout y stderr.
- Puedes retomar una carpeta local preparada usando el mismo nombre y seleccionando los archivos directamente desde `trabajos/<nombre>/`. **Quitar tarea** la retira de la lista de la sesión y deja sus copias en disco.
- Si tu script llama a archivos en subcarpetas, añade el `.sh` junto con esos archivos para conservar sus rutas. Los archivos de otras carpetas quedan en la raíz de la tarea.
- Para repetir la prueba de DOLFINx, escribe un nombre nuevo y añade directamente `test_hpc.sh` y `test_dolfinx_hpc.py` desde `trabajos/PruebaV4`.
- Escribe los archivos que quieras descargar dentro del directorio de la prueba. El descargador guarda archivos y subcarpetas normales y omite los enlaces simbólicos, las cachés `.cache` y `.config` y los archivos seleccionados como entrada para los nuevos envíos.
- Usa `python -u` o `print(..., flush=True)` para que los mensajes de Python aparezcan a medida que el programa los produce. Los mensajes pueden tardar más si el lanzador MPI o el código acumulan la salida.
- Cada envío representa un trabajo Slurm ordinario. Los arrays y los trabajos heterogéneos requieren otro esquema de IDs y logs.

## Arquitectura

| Componente | Responsabilidad |
| --- | --- |
| `hpc_gui/__main__.py` | Crea la ventana y el estado local. Cierra las sesiones SSH al terminar. |
| `hpc_gui/gui.py` | Formulario, selección de archivos, paneles, temporizadores y tareas en segundo plano. |
| `hpc_gui/workspace.py` | Prepara copias locales con las rutas relativas de los archivos elegidos. |
| `hpc_gui/ssh.py` | Perfil editable, autenticación por OpenSSH en una pseudoterminal conectada a la GUI y transporte de comandos y archivos. |
| `hpc_gui/slurm.py` | Empaqueta los archivos, reserva la carpeta mediante `mkdir`, sube el paquete, envía a Slurm y registra el comprobante remoto. También consulta el estado, lee los logs por posición y descarga los archivos. |
| `hpc_gui/history.py` | Guarda el ID y el nombre de cada prueba en SQLite por host, usuario y raíz remota. |
| `trabajos/` | Copias locales de entrada agrupadas por nombre de trabajo. |
| `resultados/` | Archivos generados por Slurm y logs agrupados por el mismo nombre. |
| `tests/test_hpc_gui.py` | Verifica el flujo de GUI y Slurm con comandos locales simulados. |

El estado local está en `.hpc_gui/`. El perfil guarda host, usuario y raíz. La autenticación y la verificación de la identidad del servidor las gestiona OpenSSH. El transporte requiere que el servidor proporcione Bash, Slurm y los comandos Linux `tar`, `stat` y `dd`.

La prueba automatizada usa exclusivamente directorios temporales y un Slurm simulado. Verifica la preparación y el envío de tres tareas separadas, la recuperación de un ID sin duplicar el trabajo y la descarga de resultados y logs.

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -v
```
