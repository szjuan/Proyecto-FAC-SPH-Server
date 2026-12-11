"""Preparación, envío y seguimiento de pruebas Slurm."""

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from shlex import quote
import shutil
import sqlite3
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from zoneinfo import ZoneInfo

from .history import Job
from .ssh import SSHError, decode


RECEIPT = ".hpc-gui-job-id"
INPUT_LIST = ".hpc-gui-inputs"
RESULT_RECEIPT = ".hpc-gui-result.json"
STATUS_COLUMNS = "JobID,JobName%20,Elapsed,NCPUs,NNodes,TotalCPU,CPUTime,State"
STEP_COLUMNS = "JobID,NTasks,AveCPU,AveRSS,MaxRSS"
FINAL_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}
CANCELLABLE_STATES = {"PENDING", "CONFIGURING", "RUNNING", "SUSPENDED"}
CANCELLABLE_ID = re.compile(r"[0-9]+(?:_[0-9]+)?")
LOG_CHUNK = 64 * 1024


def validate_name(name):
    if not re.fullmatch(r"[\w][\w .-]{0,79}", name) or name.endswith((" ", ".")):
        raise ValueError("Usa un nombre de 1 a 80 caracteres con letras, números, espacios, puntos o guiones.")


def resolve_input(folder, relative):
    if (relative.is_absolute() or ".." in relative.parts or "\n" in str(relative)
            or relative.suffix not in (".py", ".sh")):
        raise ValueError(f"Selecciona un archivo .py o .sh con ruta relativa ({relative}).")
    path = (folder / relative).resolve(strict=True)
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError(f"El archivo debe estar dentro de la carpeta local ({relative}).")
    return path


@dataclass(frozen=True)
class Submission:
    name: str
    folder: Path
    files: tuple[Path, ...]
    script: Path

    def pack(self, destination):
        validate_name(self.name)
        folder = self.folder.resolve(strict=True)
        if self.script not in self.files or self.script.suffix != ".sh":
            raise ValueError("Selecciona el script .sh que ejecutará Slurm.")
        with tarfile.open(fileobj=destination, mode="w") as archive:
            for relative in self.files:
                path = resolve_input(folder, relative)
                if relative.suffix == ".sh":
                    # Los scripts copiados desde Windows también deben llegar con LF.
                    contents = path.read_bytes().replace(b"\r\n", b"\n")
                    if relative == self.script:
                        validate_script(contents)
                    add_script(archive, relative, contents)
                else:
                    archive.add(path, arcname=relative.as_posix(), recursive=False)
            inputs = "".join(f"./{relative.as_posix()}\n" for relative in self.files)
            add_bytes(archive, INPUT_LIST, inputs.encode("utf-8"), mode=0o644)
        destination.seek(0)


def validate_script(contents):
    if not contents.startswith(b"#!"):
        raise ValueError("El script de envío debe empezar con un intérprete (por ejemplo, #!/bin/bash).")
    for line in contents.splitlines():
        parsed = line.lstrip()
        if parsed and not parsed.startswith(b"#"):
            break
        if re.match(rb"#SBATCH\s+(--array\b|-a(?:\s|\d)|hetjob\b|packjob\b)", parsed):
            raise ValueError("La aplicación admite un trabajo por envío. Usa un .sh sin arrays ni componentes heterogéneos.")


def add_script(archive, relative, contents):
    add_bytes(archive, relative.as_posix(), contents, mode=0o755)


def add_bytes(archive, name, contents, mode):
    info = tarfile.TarInfo(name)
    info.size = len(contents)
    info.mode = mode
    archive.addfile(info, BytesIO(contents))


@dataclass(frozen=True)
class QueueEntry:
    job_id: str
    state: str
    name: str


@dataclass(frozen=True)
class Status:
    text: str
    states: dict[str, str]
    queue: tuple[QueueEntry, ...] = ()
    queue_error: str = ""


@dataclass(frozen=True)
class LogChunk:
    offset: int
    data: bytes
    reset: bool


class Slurm:
    def __init__(self, ssh, history):
        self.ssh = ssh
        self.history = history

    def submit(self, profile, plan):
        if any(job.name == plan.name for job in self.history.removed_remote(profile)):
            raise ValueError("Ese nombre pertenece a un trabajo del historial. Usa un nombre nuevo para el envío.")
        with TemporaryFile() as archive:
            plan.pack(archive)
            remote = quote(str(PurePosixPath(profile.root) / plan.name))
            try:
                self.ssh.run(profile, f"mkdir -- {remote}")
            except SSHError as exc:
                raise SSHError(f"No se pudo reservar una carpeta nueva para «{plan.name}». {exc}") from exc
            try:
                self.ssh.run(profile, f"tar -xf - -C {remote}", source=archive, timeout=300)
            except SSHError as exc:
                raise SSHError(f"La carpeta ya se creó, pero la subida falló antes de sbatch. {exc}") from exc
        script = quote("./" + plan.script.as_posix())
        command = (
            f"cd -- {remote} || exit 1\n"
            "export PYTHONUNBUFFERED=1\n"
            "unset SBATCH_OUTPUT SBATCH_ERROR SBATCH_CHDIR SBATCH_ARRAY_INX\n"
            "id=$(sbatch --parsable --chdir=\"$PWD\" --open-mode=append "
            f"--job-name={quote(plan.name)} "
            f"--output=slurm-%j.out --error=slurm-%j.err {script}) || exit $?\n"
            'id=${id%%;*}\n'
            'case "$id" in ""|*[!0-9]*) exit 1;; esac\n'
            f'printf "%s\\n" "$id" > {RECEIPT}.tmp && mv -- {RECEIPT}.tmp {RECEIPT} || exit 1\n'
            'printf "HPC_GUI_JOB_ID=%s\\n" "$id"'
        )
        try:
            result = self.ssh.run(profile, command)
            match = re.search(rb"^HPC_GUI_JOB_ID=(\d+)$", result.stdout, re.MULTILINE)
            if not match:
                raise SSHError("La respuesta no contiene un ID de Slurm.")
            return self._save(profile, plan.name, match[1].decode("ascii"))
        except (SSHError, OSError, sqlite3.Error) as exc:
            raise SSHError(
                f"No se pudo confirmar el envío de «{plan.name}». Usa Recuperar ID antes de volver a enviar. {exc}"
            ) from exc

    def _save(self, profile, name, job_id):
        job = Job(profile, name, job_id)
        self.history.save(job)
        return job

    def recover(self, profile, name):
        validate_name(name)
        marker = quote(str(PurePosixPath(profile.root) / name / RECEIPT))
        result = self.ssh.run(profile, f"cat -- {marker}")
        job_id = decode(result.stdout).strip()
        if not re.fullmatch(r"[0-9]+", job_id):
            raise SSHError("El registro remoto no contiene un ID válido.")
        return self._save(profile, name, job_id)

    def status(self, profile, jobs, *, include_queue=False):
        now = datetime.now(ZoneInfo("America/Bogota"))
        heading = f"Consulta: {now:%Y-%m-%d %H:%M:%S %Z}"
        queue, queue_error = self.queue(profile) if include_queue else ((), "")
        if not jobs:
            text = f"{heading}\n\nAún no hay trabajos registrados por la aplicación."
            return Status(text, {}, queue, queue_error)
        job_ids = {job.job_id for job in jobs}
        ids = ",".join(sorted(job_ids, key=int))
        accounting = self.ssh.run(profile, f"sacct -j {ids} --format={STATUS_COLUMNS}")
        machine = self.ssh.run(
            profile, f"sacct -X -n -P -j {ids} --format=JobIDRaw,State",
        )
        states = {
            job_id: state.split()[0].rstrip("+")
            for job_id, state in (
                line.split("|", 1) for line in decode(machine.stdout).splitlines() if "|" in line
            )
            if job_id in job_ids and state.strip()
        }
        states.update({entry.job_id: entry.state for entry in queue if entry.job_id in job_ids})
        steps = self.ssh.run(profile, f"sstat -j {ids} --allsteps --format={STEP_COLUMNS}", check=False)
        parts = [
            heading,
            decode(accounting.stdout).rstrip(), decode(steps.stdout).rstrip(),
        ]
        if steps.stderr or steps.returncode:
            parts.append(decode(steps.stderr).strip() or f"sstat terminó con código {steps.returncode}.")
        return Status("\n\n".join(part for part in parts if part), states, queue, queue_error)

    def queue(self, profile):
        result = self.ssh.run(
            profile, f"squeue --noheader --states=all --user={quote(profile.user)} --format='%i|%T|%j'",
            check=False,
        )
        if result.returncode:
            return (), decode(result.stderr).strip() or f"Error de squeue ({result.returncode})."
        entries = []
        for line in decode(result.stdout).splitlines():
            fields = [field.strip() for field in line.split("|", 2)]
            if len(fields) == 3 and fields[0] and fields[1]:
                entries.append(QueueEntry(*fields))
        return tuple(entries), ""

    def queue_output(self, profile):
        result = self.ssh.run(profile, f"squeue --user={quote(profile.user)}")
        return decode(result.stdout).rstrip()

    def cancel(self, profile, job_id):
        if not CANCELLABLE_ID.fullmatch(job_id):
            raise ValueError("Selecciona el ID de un trabajo individual de Slurm.")
        entries, error = self.queue(profile)
        if error:
            raise SSHError(f"No se pudo verificar la cola de Slurm. {error}")
        if not any(entry.job_id == job_id and entry.state in CANCELLABLE_STATES for entry in entries):
            raise SSHError(f"El trabajo {job_id} ya no está activo en la cola de este usuario.")
        self.ssh.run(profile, f"scancel {job_id}")

    def delete_remote(self, job):
        validate_name(job.name)
        if not re.fullmatch(r"[0-9]+", job.job_id) or job not in self.history.list(job.profile):
            raise ValueError("La carpeta debe pertenecer a un trabajo registrado por la GUI.")
        status = self.status(job.profile, [job], include_queue=True)
        if status.queue_error:
            raise SSHError(f"No se pudo verificar la cola de Slurm. {status.queue_error}")
        if status.states.get(job.job_id) not in FINAL_STATES:
            raise SSHError("Slurm aún no confirma que el trabajo haya terminado.")
        folder = quote(str(job.directory))
        command = (
            f"folder={folder}\n"
            f'marker="$folder/{RECEIPT}"\n'
            'if [ -L "$folder" ]; then echo "La carpeta remota es un enlace simbólico." >&2; exit 1; fi\n'
            'if [ ! -e "$folder" ]; then exit 0; fi\n'
            f'if [ ! -d "$folder" ] || [ -L "$marker" ] || [ ! -f "$marker" ] || '
            f'[ "$(cat -- "$marker")" != {job.job_id} ]; then\n'
            '    echo "El comprobante de la carpeta remota no coincide con el ID de Slurm." >&2\n'
            '    exit 1\n'
            'fi\n'
            'rm -rf -- "$folder"'
        )
        self.ssh.run(job.profile, command, timeout=300)
        self.history.mark_remote_removed(job)

    def read_saved_log(self, job, destination, extension, offset):
        path = destination / job.name / job.log_name(extension)
        if not path.is_file():
            return LogChunk(0, b"", offset != 0)
        with path.open("rb") as handle:
            start = offset if path.stat().st_size >= offset else 0
            handle.seek(start)
            data = handle.read(LOG_CHUNK)
        return LogChunk(start + len(data), data, start != offset)

    def read_log(self, job, extension, offset):
        file = quote(str(job.directory / job.log_name(extension)))
        result = self.ssh.run(job.profile, (
            f"file={file}\n"
            'if [ ! -e "$file" ]; then printf "%s\\n" 0; exit 0; fi\n'
            'size=$(stat -c %s -- "$file") || exit 1\n'
            f'start={offset}\n'
            'if [ "$size" -lt "$start" ]; then start=0; fi\n'
            'printf "%s\\n" "$start"\n'
            'dd if="$file" bs=65536 iflag=skip_bytes,count_bytes '
            f'skip="$start" count={LOG_CHUNK} status=none'
        ))
        start, separator, data = result.stdout.partition(b"\n")
        if not separator or not start.isdigit():
            raise SSHError("El servidor no devolvió una posición de lectura válida.")
        start = int(start)
        return LogChunk(start + len(data), data, start != offset)

    @staticmethod
    def result_receipt(job):
        return {"host": job.profile.host, "user": job.profile.user,
                "root": job.profile.root, "job_id": job.job_id}

    def has_results(self, job, destination):
        final = destination / job.name
        if final.is_symlink():
            return False
        try:
            receipt = (final / RESULT_RECEIPT).read_text(encoding="utf-8")
            return json.loads(receipt) == self.result_receipt(job)
        except (OSError, ValueError):
            return False

    def download(self, job, destination):
        validate_name(job.name)
        final = destination / job.name
        if self.has_results(job, destination):
            return final
        if final.exists() or final.is_symlink():
            raise FileExistsError(f"Ya existe una carpeta de resultados para otro trabajo: {final}")
        state = self.status(job.profile, [job]).states.get(job.job_id)
        if state not in FINAL_STATES:
            raise SSHError("Slurm aún no confirma que el trabajo haya terminado.")
        destination.mkdir(parents=True, exist_ok=True)
        command = (
            f"cd -- {quote(str(job.directory))} || exit 1\n"
            "tar -cf - --exclude=./.cache --exclude=./.config ."
        )
        with TemporaryDirectory(prefix=".descarga-", dir=destination) as temporary, TemporaryFile() as archive:
            self.ssh.run(job.profile, command, target=archive, timeout=3600)
            archive.seek(0)
            staged = Path(temporary)
            extract_results(archive, staged)
            (staged / RESULT_RECEIPT).write_text(json.dumps(self.result_receipt(job)), encoding="utf-8")
            if self.has_results(job, destination):
                return final
            if final.exists() or final.is_symlink():
                raise FileExistsError(f"Ya existe la carpeta de descarga: {final}")
            staged.rename(final)
        return final


def extract_results(archive, destination):
    with tarfile.open(fileobj=archive, mode="r:") as bundle:
        ignored = {PurePosixPath(name) for name in (RECEIPT, INPUT_LIST, RESULT_RECEIPT)}
        for entry in bundle.getmembers():
            if PurePosixPath(entry.name) == PurePosixPath(INPUT_LIST) and entry.isfile():
                with bundle.extractfile(entry) as inputs:
                    ignored.update(PurePosixPath(line) for line in inputs.read().decode("utf-8").split("\n") if line)
                break
        for member in bundle:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"La descarga contiene una ruta fuera de los resultados ({member.name}).")
            if relative in ignored:
                continue
            target = destination.joinpath(*relative.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile() or member.islnk():
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
