"""Transporte OpenSSH y pseudoterminal local de autenticación."""

import codecs
from dataclasses import dataclass
import errno
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import pty
from queue import SimpleQueue
import re
import select
from shlex import quote
import subprocess
import sys
import termios
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from typing import BinaryIO, Callable


@dataclass(frozen=True)
class Profile:
    host: str
    user: str
    root: str

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", self.user):
            raise ValueError("Introduce un usuario SSH válido.")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.host):
            raise ValueError("Introduce un host, una IP v4 o un alias SSH válido.")
        root = PurePosixPath(self.root)
        if not self.root.startswith("/") or ".." in root.parts or any(
            ord(char) < 32 for char in self.root
        ):
            raise ValueError("La raíz remota debe ser una ruta absoluta sin componentes '..'.")
        object.__setattr__(self, "root", "/" + str(root).lstrip("/"))

    @property
    def destination(self):
        return f"{self.user}@{self.host}"


class SSHError(RuntimeError):
    pass


class AuthTerminal:
    def __init__(self, display: Callable[[str], None]):
        self.display = display
        self.responses = SimpleQueue()
        self.cancelled = Event()

    def send(self, response: str):
        self.responses.put(response.encode("utf-8") + b"\n")

    def cancel(self):
        self.cancelled.set()

    def run(self, args, timeout=180):
        master, slave = pty.openpty()
        try:
            attributes = termios.tcgetattr(slave)
            attributes[3] &= ~(termios.ECHO | termios.ECHONL)
            termios.tcsetattr(slave, termios.TCSANOW, attributes)
            # El hijo necesita su propio /dev/tty para los prompts de OpenSSH.
            attach_tty = (
                "import fcntl, os, sys, termios;"
                "fcntl.ioctl(0, termios.TIOCSCTTY, 0);"
                "os.execvp(sys.argv[1], sys.argv[1:])"
            )
            process = subprocess.Popen(
                [sys.executable, "-c", attach_tty, *args],
                stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
                env={**os.environ, "SSH_ASKPASS_REQUIRE": "never", "TERM": "dumb"},
            )
        except BaseException:
            os.close(master)
            raise
        finally:
            os.close(slave)

        try:
            return self._communicate(master, process, monotonic() + timeout)
        finally:
            os.close(master)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def _communicate(self, master, process, deadline):
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending = b""
        while True:
            if self.cancelled.is_set():
                raise SSHError("Conexión SSH cancelada.")
            if monotonic() >= deadline:
                raise SSHError("Se agotó el tiempo para responder a SSH.")
            code = process.poll()
            if not pending and not self.responses.empty():
                pending = self.responses.get_nowait()
            readable, writable, _ = select.select(
                [master], [master] if pending and code is None else [], [], 0.1 if code is None else 0
            )
            if readable:
                try:
                    data = os.read(master, 8192)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    data = b""
                if not data:
                    self.display(decoder.decode(b"", final=True))
                    return process.wait(timeout=2)
                self.display(decoder.decode(data))
            if writable:
                pending = pending[os.write(master, pending):]
            if code is not None and not readable:
                self.display(decoder.decode(b"", final=True))
                return code


class SSHSession:
    def __init__(self):
        # OpenSSH impone un límite corto a la ruta de los sockets Unix.
        self._directory = TemporaryDirectory(prefix="hpc-gui-", dir="/tmp")
        self._profiles = set()

    def _base(self, profile):
        digest = sha256(profile.destination.encode()).hexdigest()[:20]
        socket = Path(self._directory.name) / digest
        return ["ssh", "-S", str(socket), "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]

    def connect(self, profile, terminal: AuthTerminal):
        base = self._base(profile)
        check = subprocess.run(
            [*base, "-O", "check", profile.destination], capture_output=True,
            timeout=15,
        )
        if terminal.cancelled.is_set():
            raise SSHError("Conexión SSH cancelada.")
        if check.returncode:
            code = terminal.run(
                [*base, "-M", "-N", "-f", "-o", "ControlPersist=10m",
                 "-o", "BatchMode=no", profile.destination],
            )
            if code:
                raise SSHError("Falló la conexión SSH. Revisa la terminal de conexión.")
        self._profiles.add(profile)

    def run(self, profile, command, *, source: BinaryIO | None = None,
            target: BinaryIO | None = None, timeout=30, check=True):
        # bash fija la sintaxis usada por la capa Slurm aunque el shell del usuario sea distinto.
        args = [
            *self._base(profile), "-T", "-o", "BatchMode=yes", "-o", "ControlMaster=no",
            profile.destination, "bash -c " + quote(command),
        ]
        try:
            result = subprocess.run(
                args, stdin=source if source is not None else subprocess.DEVNULL,
                stdout=target if target is not None else subprocess.PIPE,
                stderr=subprocess.PIPE, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise SSHError("La operación SSH superó el tiempo de espera.") from exc
        if check and result.returncode:
            detail = decode(result.stderr).strip() or f"código {result.returncode}"
            raise SSHError(detail)
        return result

    def close(self):
        try:
            for profile in {item.destination: item for item in self._profiles}.values():
                try:
                    subprocess.run(
                        [*self._base(profile), "-O", "exit", profile.destination],
                        capture_output=True, timeout=3,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
        finally:
            self._directory.cleanup()


def decode(data):
    return data.decode("utf-8", errors="replace")
