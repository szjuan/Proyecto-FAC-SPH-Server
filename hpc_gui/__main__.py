"""Inicia la aplicación desde VS Code o con python3 -m hpc_gui."""

from pathlib import Path
import sys

from PyQt6.QtWidgets import QApplication

PROJECT = Path(__file__).resolve().parents[1]

# «Run Python File» de VS Code ejecuta este archivo sin contexto de paquete.
if not __package__:
    sys.path.insert(0, str(PROJECT))
    __package__ = "hpc_gui"

from .gui import MainWindow
from .history import History
from .slurm import Slurm
from .ssh import SSHSession


def main():
    app = QApplication(sys.argv)
    ssh = SSHSession()
    try:
        history = History(PROJECT / ".hpc_gui" / "jobs.sqlite3")
        window = MainWindow(Slurm(ssh, history), history, PROJECT)
        window.show()
        return app.exec()
    finally:
        if "window" in locals():
            window.pool.waitForDone()
        ssh.close()


if __name__ == "__main__":
    raise SystemExit(main())
