"""Interfaz de escritorio y coordinación de operaciones en segundo plano."""

import codecs
from dataclasses import dataclass, field
from os.path import commonpath
from pathlib import Path
import sqlite3

from PyQt6.QtCore import QFile, QObject, QRunnable, QSettings, QSignalBlocker, QThreadPool, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFontDatabase, QIcon, QPainter, QPixmap, QTextCursor
from PyQt6.QtWidgets import (
    QFileDialog, QComboBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QSplitter, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from .history import Job
from .slurm import CANCELLABLE_ID, CANCELLABLE_STATES, FINAL_STATES, QueueEntry, Submission, validate_name
from .ssh import AuthTerminal, Profile
from .workspace import Workspace


@dataclass
class Draft:
    workspace: Workspace
    name: str = ""
    files: dict[Path, Path] = field(default_factory=dict)
    anchor: Path | None = None
    script: Path | None = None
    prepared: Path | None = None
    job_id: str | None = None
    error: str = ""
    custom_name: bool = False
    submission_attempted: bool = False


class WorkerSignals(QObject):
    finished = pyqtSignal(str, object, object)


class Worker(QRunnable):
    def __init__(self, key, operation):
        super().__init__()
        self.key = key
        self.operation = operation
        self.signals = WorkerSignals()

    def run(self):
        try:
            value = self.operation()
        except Exception as exc:
            self.signals.finished.emit(self.key, None, exc)
        else:
            self.signals.finished.emit(self.key, value, None)


def console(limit):
    widget = QPlainTextEdit()
    widget.setReadOnly(True)
    widget.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
    widget.setMaximumBlockCount(limit)
    widget.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    return widget


def status_icon(glyph, color):
    pixmap = QPixmap(18, 18)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setPen(QColor(color))
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(16)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, glyph)
    return QIcon(pixmap)


class MainWindow(QMainWindow):
    ssh_text = pyqtSignal(str)

    def __init__(self, service, history, project):
        super().__init__()
        self.slurm = service
        self.history = history
        self.project = project
        self.results = project / "resultados"
        self.download_attempts = set()
        self.profile = None
        self.last_directory = project / "trabajos" if (project / "trabajos").is_dir() else project
        self.jobs = []
        self.states = {}
        self.remote_removed = set()
        self.local_removed = set()
        self.queue_entries = ()
        self.icons = {
            "success": status_icon("✓", "#16834b"),
            "active": status_icon("●", "#b77900"),
            "failure": status_icon("×", "#c53636"),
            "draft": status_icon("○", "#747984"),
            "removed": status_icon("⊖", "#526f94"),
        }
        self.settings = QSettings(str(project / ".hpc_gui" / "profile.ini"), QSettings.Format.IniFormat)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.tasks = {}
        self.auth_terminal = None
        self.log_generation = 0
        self.offsets = {}
        self.decoders = {}
        self.setWindowTitle("FAC · Trabajos HPC")
        available = self.screen().availableGeometry()
        self.resize(min(1300, available.width() - 24), min(890, available.height() - 24))
        self.build_ui()
        self.add_draft()
        self.ssh_text.connect(self.show_ssh_text)
        self.status_timer = QTimer(self, interval=120_000)
        self.status_timer.timeout.connect(self.refresh_status)
        self.status_timer.start()
        self.log_timer = QTimer(self, interval=3_000)
        self.log_timer.timeout.connect(self.refresh_logs)
        self.log_timer.start()
        self.update_buttons()

    def build_ui(self):
        body = QWidget()
        body.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid palette(mid);
                border-radius: 7px;
                margin-top: 12px;
                padding: 6px 8px 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 9px;
                padding: 0 5px;
            }
            QPushButton#submitButton:enabled {
                background: palette(highlight);
                color: palette(highlighted-text);
                border: 1px solid palette(highlight);
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: bold;
            }
        """)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 10, 14, 8)
        layout.setSpacing(8)
        layout.addWidget(self.connection_box())
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.submission_box())
        splitter.addWidget(self.monitor_box())
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([305, 465])
        layout.addWidget(splitter, 1)

        self.message = QLabel("Conecta al HPC para enviar y seguir tus trabajos.")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)
        self.setCentralWidget(body)

    def connection_box(self):
        box = QGroupBox("1. Conectar al HPC")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(9, 4, 9, 4)
        layout.setSpacing(5)
        self.connection_fields = QWidget()
        fields = QGridLayout(self.connection_fields)
        fields.setContentsMargins(0, 0, 0, 0)
        self.host = QLineEdit(self.settings.value("host", "10.34.1.39"))
        self.user = QLineEdit(self.settings.value("user", "sanchez_ja"))
        self.root = QLineEdit(self.settings.value("root", "/zine/HPC02S1/facrom/jas_fenicsx"))
        for column, (label, field, stretch) in enumerate((
            ("Host o alias SSH", self.host, 2),
            ("Usuario", self.user, 2),
            ("Raíz remota", self.root, 5),
        )):
            caption = QLabel(label)
            caption.setBuddy(field)
            fields.addWidget(caption, 0, column * 2)
            fields.addWidget(field, 0, column * 2 + 1)
            fields.setColumnStretch(column * 2 + 1, stretch)
        self.connect_button = QPushButton("Conectar por SSH")
        self.connect_button.clicked.connect(self.connect_ssh)
        self.cancel_connection = QPushButton("Cancelar")
        self.cancel_connection.clicked.connect(self.cancel_ssh)
        fields.addLayout(self.row(self.connect_button, self.cancel_connection), 0, 6)
        layout.addWidget(self.connection_fields)
        self.connection_label = QLabel("Sin conexión")
        self.connection_label.setWordWrap(True)
        self.terminal_toggle = QToolButton(text="Terminal SSH", checkable=True)
        connection_status = QHBoxLayout()
        connection_status.addWidget(self.connection_label, 1)
        self.edit_connection = QToolButton(text="Editar conexión", checkable=True)
        self.edit_connection.toggled.connect(self.connection_fields.setVisible)
        self.edit_connection.hide()
        connection_status.addWidget(self.edit_connection)
        connection_status.addWidget(self.terminal_toggle)
        layout.addLayout(connection_status)
        self.terminal_panel = QWidget()
        terminal_layout = QVBoxLayout(self.terminal_panel)
        terminal_layout.setContentsMargins(0, 0, 0, 0)
        self.ssh_console = console(400)
        self.ssh_console.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.ssh_console.setFixedHeight(90)
        terminal_layout.addWidget(self.ssh_console)
        self.ssh_response = QLineEdit()
        self.ssh_response.setEchoMode(QLineEdit.EchoMode.Password)
        self.ssh_response.setPlaceholderText("Contraseña o respuesta de SSH")
        self.ssh_response.returnPressed.connect(self.send_ssh_response)
        self.send_response = QPushButton("Responder")
        self.send_response.clicked.connect(self.send_ssh_response)
        terminal_layout.addLayout(self.row(self.ssh_response, self.send_response))
        layout.addWidget(self.terminal_panel)
        self.terminal_toggle.toggled.connect(self.terminal_panel.setVisible)
        self.terminal_panel.hide()
        for field in (self.host, self.user, self.root):
            field.textEdited.connect(self.profile_changed)
        return box

    def submission_box(self):
        box = QGroupBox("2. Preparar y enviar tareas")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(9, 4, 9, 6)
        layout.setSpacing(6)
        self.draft_list = QListWidget()
        self.draft_list.setMinimumHeight(174)
        self.draft_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.draft_list.currentItemChanged.connect(self.pick_task)
        layout.addWidget(self.draft_list, 1)
        actions = QHBoxLayout()
        self.new_button = QPushButton("Nueva tarea")
        self.new_button.clicked.connect(self.add_draft)
        actions.addWidget(self.new_button)
        self.remove_draft_button = QPushButton("Quitar tarea")
        self.remove_draft_button.clicked.connect(self.remove_draft)
        actions.addWidget(self.remove_draft_button)
        self.delete_files_button = QPushButton("Eliminar archivos locales")
        self.delete_files_button.clicked.connect(self.delete_local_files)
        actions.addWidget(self.delete_files_button)
        self.recover_button = QPushButton("Recuperar ID")
        self.recover_button.clicked.connect(self.recover)
        actions.addWidget(self.recover_button)
        self.cancel_job_button = QPushButton("Cancelar en Slurm")
        self.cancel_job_button.clicked.connect(self.cancel_job)
        actions.addWidget(self.cancel_job_button)
        self.delete_remote_button = QPushButton("Borrar archivos del servidor")
        self.delete_remote_button.clicked.connect(self.delete_remote_files)
        actions.addWidget(self.delete_remote_button)
        actions.addStretch()
        self.submit_button = QPushButton("Enviar tareas listas")
        self.submit_button.setObjectName("submitButton")
        self.submit_button.clicked.connect(self.submit)
        actions.addWidget(self.submit_button)
        layout.addLayout(actions)

        editor_row = QHBoxLayout()
        editor = QWidget()
        form = QFormLayout(editor)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(5)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Nombre del archivo .py")
        self.name.textChanged.connect(self.change_draft_name)
        self.name.editingFinished.connect(self.prepare_files)
        form.addRow("Nombre", self.name)
        self.script = QComboBox()
        self.script.currentIndexChanged.connect(self.change_script)
        form.addRow("Script para sbatch", self.script)
        self.local_job = QLabel()
        self.local_job.setWordWrap(True)
        form.addRow(self.local_job)
        editor_row.addWidget(editor, 2)

        file_area = QVBoxLayout()
        file_area.setSpacing(4)
        file_actions = QHBoxLayout()
        file_actions.addWidget(QLabel("Archivos"))
        file_actions.addStretch()
        self.add_button = QPushButton("Añadir archivos .sh y .py")
        self.add_button.clicked.connect(self.add_files)
        file_actions.addWidget(self.add_button)
        self.remove_button = QPushButton("Quitar selección")
        self.remove_button.clicked.connect(self.remove_files)
        file_actions.addWidget(self.remove_button)
        file_area.addLayout(file_actions)
        self.files = QListWidget()
        self.files.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.files.setFixedHeight(60)
        self.files.itemSelectionChanged.connect(self.update_buttons)
        file_area.addWidget(self.files)
        editor_row.addLayout(file_area, 3)
        layout.addLayout(editor_row)
        return box

    def monitor_box(self):
        box = QGroupBox("3. Seguir resultados")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(9, 4, 9, 6)
        layout.setSpacing(5)
        self.job_picker = QComboBox()
        self.job_picker.currentIndexChanged.connect(self.select_job)
        label = QLabel("Trabajo")
        label.setBuddy(self.job_picker)
        picker = QHBoxLayout()
        picker.addWidget(label)
        picker.addWidget(self.job_picker, 1)
        self.download_button = QPushButton("Descargar resultados")
        self.download_button.clicked.connect(self.download)
        picker.addWidget(self.download_button)
        layout.addLayout(picker)
        self.output = {extension: console(6000) for extension in ("out", "err")}
        self.monitor_tabs = QTabWidget()
        self.monitor_tabs.addTab(self.output["out"], "Salida estándar")
        self.monitor_tabs.addTab(self.output["err"], "Errores")
        self.monitor_tabs.addTab(self.status_box(), "Estado de Slurm")
        self.queue_tab = self.queue_box()
        self.monitor_tabs.addTab(self.queue_tab, "Cola de Slurm (squeue)")
        self.monitor_tabs.currentChanged.connect(self.monitor_tab_changed)
        layout.addWidget(self.monitor_tabs, 1)
        self.log_message = QLabel()
        self.log_message.setWordWrap(True)
        self.log_message.hide()
        layout.addWidget(self.log_message)
        return box

    def status_box(self):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        self.status_output = console(0)
        layout.addWidget(self.status_output, 1)
        self.status_message = QLabel()
        self.status_message.setWordWrap(True)
        self.status_message.hide()
        layout.addWidget(self.status_message)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Consulta automática cada 120 s · hora de Bogotá"), 1)
        self.refresh_button = QPushButton("Consultar ahora")
        self.refresh_button.clicked.connect(self.refresh_status)
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)
        return box

    def queue_box(self):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        self.queue_console = console(0)
        self.queue_console.setPlainText("Conecta al HPC para consultar la cola.")
        layout.addWidget(self.queue_console, 1)
        self.refresh_queue_button = QPushButton("Actualizar cola")
        self.refresh_queue_button.clicked.connect(self.refresh_queue_console)
        layout.addWidget(self.refresh_queue_button, alignment=Qt.AlignmentFlag.AlignRight)
        return box

    def monitor_tab_changed(self):
        if self.monitor_tabs.currentWidget() is self.queue_tab:
            self.refresh_queue_console()

    def refresh_queue_console(self):
        profile = self.profile
        if profile is None or "queue_console" in self.tasks:
            return
        self.queue_console.setPlainText("Consultando squeue…")

        def finished(output, error):
            if self.profile != profile:
                self.monitor_tab_changed()
                return
            self.queue_console.setPlainText(str(error) if error else output or "La cola está vacía.")

        self.dispatch("queue_console", lambda: self.slurm.queue_output(profile), finished)

    @staticmethod
    def row(*widgets):
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        return row

    @staticmethod
    def console_message(label, text):
        label.setText(text)
        label.setVisible(bool(text))

    def dispatch(self, key, operation, callback):
        if key in self.tasks:
            return
        worker = Worker(key, operation)
        worker.signals.finished.connect(self.task_finished)
        self.tasks[key] = worker, callback
        self.update_buttons()
        self.pool.start(worker)

    def task_finished(self, key, value, error):
        _, callback = self.tasks.pop(key)
        callback(value, error)
        self.update_buttons()

    def update_buttons(self):
        connected = self.profile is not None
        connecting = "connect" in self.tasks
        submitting = "submit" in self.tasks or "recover" in self.tasks
        draft = self.current_draft()
        editable = draft is not None and draft.job_id is None and not submitting
        selected = self.job_picker.currentData()
        for field in (self.host, self.user, self.root):
            field.setEnabled(not connecting and not submitting)
        self.connect_button.setEnabled(not connecting and not submitting)
        self.cancel_connection.setEnabled(connecting)
        self.cancel_connection.setVisible(connecting)
        self.ssh_response.setEnabled(connecting)
        self.send_response.setEnabled(connecting)
        self.ssh_response.setVisible(connecting)
        self.send_response.setVisible(connecting)
        self.new_button.setEnabled(not submitting)
        self.remove_draft_button.setEnabled(draft is not None and not submitting)
        self.delete_files_button.setEnabled(
            not submitting and self.deletable_directory(self.current_task()) is not None
        )
        task = self.current_task()
        self.cancel_job_button.setEnabled(self.can_cancel(task))
        self.delete_remote_button.setEnabled(self.can_delete_remote(task))
        self.name.setEnabled(editable)
        self.add_button.setEnabled(editable)
        self.remove_button.setEnabled(editable and bool(self.files.selectedItems()))
        self.script.setEnabled(editable)
        count = sum(
            bool(task.name and task.script and task.job_id is None)
            for task in self.drafts()
        )
        self.submit_button.setText(f"Enviar tareas listas ({count})" if count else "Enviar tareas listas")
        self.submit_button.setEnabled(connected and not submitting and count > 0)
        self.recover_button.setEnabled(connected and editable and bool(draft.name))
        self.refresh_button.setEnabled(connected and "status" not in self.tasks)
        self.refresh_queue_button.setEnabled(connected and "queue_console" not in self.tasks)
        self.download_button.setEnabled(bool(
            connected and selected and selected not in self.remote_removed
            and self.states.get(selected.job_id) in FINAL_STATES
            and "download" not in self.tasks and "delete_remote" not in self.tasks
        ))

    def profile_changed(self):
        if self.profile is not None:
            self.profile = None
            self.connection_label.setText("Perfil modificado. Pulsa Conectar por SSH.")
            self.edit_connection.hide()
            self.connection_fields.show()
            self.states.clear()
            self.queue_entries = ()
            self.download_attempts.clear()
            self.load_jobs()
            self.status_output.clear()
            self.queue_console.setPlainText("Conecta al HPC para consultar la cola.")
            self.console_message(self.status_message, "")
        self.update_buttons()

    def connect_ssh(self):
        try:
            profile = Profile(self.host.text().strip(), self.user.text().strip(), self.root.text().strip())
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        terminal = AuthTerminal(self.ssh_text.emit)
        self.auth_terminal = terminal
        self.terminal_toggle.setChecked(True)
        self.ssh_console.setPlainText(f"Conectando a {profile.destination}…\n")
        self.connection_label.setText("Conectando…")
        self.message.setText("Cuando aparezca la solicitud de SSH, escribe tu respuesta y pulsa Enter.")

        def finished(_, error):
            self.auth_terminal = None
            self.ssh_response.clear()
            if error:
                self.connection_label.setText("Conexión SSH sin confirmar")
                self.message.setText(str(error))
                return
            self.profile = profile
            for field in ("host", "user", "root"):
                self.settings.setValue(field, getattr(profile, field))
            self.settings.sync()
            self.connection_label.setText(f"Sesión para {profile.destination}")
            self.edit_connection.setChecked(False)
            self.edit_connection.show()
            self.connection_fields.hide()
            self.show_ssh_text("\nSesión SSH lista.\n")
            self.terminal_toggle.setChecked(False)
            self.message.setText(f"Raíz remota {profile.root}")
            self.load_jobs()
            self.refresh_status()
            self.monitor_tab_changed()

        self.dispatch("connect", lambda: self.slurm.ssh.connect(profile, terminal), finished)
        self.ssh_response.setFocus()

    def show_ssh_text(self, text):
        cursor = self.ssh_console.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text.replace("\r", ""))
        self.ssh_console.setTextCursor(cursor)

    def send_ssh_response(self):
        if self.auth_terminal is not None:
            self.auth_terminal.send(self.ssh_response.text())
            self.ssh_response.clear()

    def cancel_ssh(self):
        if self.auth_terminal is not None:
            self.auth_terminal.cancel()
            self.ssh_response.clear()

    def closeEvent(self, event):
        self.cancel_ssh()
        super().closeEvent(event)

    def current_task(self):
        item = self.draft_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def current_draft(self):
        task = self.current_task()
        return task if isinstance(task, Draft) else None

    def drafts(self):
        return [
            task
            for index in range(self.draft_list.count())
            if isinstance(task := self.draft_list.item(index).data(Qt.ItemDataRole.UserRole), Draft)
        ]

    def add_draft(self):
        draft = Draft(Workspace(self.project / "trabajos"))
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, draft)
        self.draft_list.addItem(item)
        self.draft_list.setCurrentItem(item)
        self.update_draft_rows()
        self.name.setFocus()

    def remove_draft(self):
        if self.current_draft():
            self.draft_list.takeItem(self.draft_list.currentRow())
            if not self.draft_list.count():
                self.add_draft()

    def pick_task(self):
        task = self.current_task()
        if isinstance(task, Job):
            for index in range(self.job_picker.count()):
                if self.job_picker.itemData(index) == task:
                    self.job_picker.setCurrentIndex(index)
                    break
        self.show_draft()

    def show_draft(self):
        task = self.current_task()
        draft = task if isinstance(task, Draft) else None
        with QSignalBlocker(self.name), QSignalBlocker(self.files), QSignalBlocker(self.script):
            self.name.setText(task.name if task else "")
            self.files.clear()
            files = draft.files if draft else {}
            if isinstance(task, Job):
                local = self.local_directory(task.name)
                if local is not None:
                    files = {file.relative_to(local): file for file in sorted(local.rglob("*"))
                             if file.suffix in (".py", ".sh") and file.is_file()}
            for relative, source in files.items():
                item = QListWidgetItem(relative.as_posix())
                item.setToolTip(str(source))
                self.files.addItem(item)
            self.script.clear()
            if draft:
                self.script.addItems([path.as_posix() for path in draft.files if path.suffix == ".sh"])
            self.script.setCurrentText(draft.script.as_posix() if draft and draft.script else "")
        self.update_draft_rows()

    def update_draft_rows(self):
        for index in range(self.draft_list.count()):
            item = self.draft_list.item(index)
            task = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(task, Draft):
                status = "Revisar" if task.error else "Lista" if task.prepared and task.script else "Borrador"
                item.setText(f"{task.name or 'Tarea sin nombre'} · {status}")
                item.setIcon(self.icons["failure" if task.error else "draft"])
                item.setToolTip(task.error or task.name)
            else:
                state = task.state if isinstance(task, QueueEntry) else self.states.get(task.job_id)
                icon, label = self.job_indicator(state)
                tooltip = f"{task.name} · {task.job_id} · {state or label}"
                if task in self.remote_removed:
                    icon, label = "removed", "Borrado del servidor"
                    tooltip = f"{tooltip} · {label}"
                item.setText(f"{task.name} · {task.job_id} · {label}")
                item.setIcon(self.icons[icon])
                item.setToolTip(tooltip)
        task = self.current_task()
        if isinstance(task, Draft):
            detail = f"Archivos en trabajos/{task.prepared.name}/" if task.prepared else ""
            self.local_job.setText(task.error or detail)
        elif isinstance(task, Job):
            detail = f"Resultados en resultados/{task.name}/" if self.slurm.has_results(task, self.results) else ""
            if task in self.remote_removed:
                detail = " · ".join(part for part in (detail, "Carpeta borrada del servidor") if part)
            self.local_job.setText(detail)
        elif isinstance(task, QueueEntry):
            self.local_job.setText("Trabajo detectado en la cola de Slurm.")
        else:
            self.local_job.clear()
        self.update_buttons()

    @staticmethod
    def job_indicator(state):
        if state == "COMPLETED":
            return "success", "Completado"
        if state in FINAL_STATES:
            return "failure", "Fallido" if state == "FAILED" else state
        if state == "PENDING":
            return "active", "En cola"
        if state:
            return "active", "En proceso"
        return "draft", "Estado sin confirmar"

    def local_directory(self, name):
        try:
            validate_name(name)
        except ValueError:
            return None
        root = self.project / "trabajos"
        path = root / name
        return path if not root.is_symlink() and not path.is_symlink() and path.is_dir() else None

    def deletable_directory(self, task):
        if isinstance(task, Draft):
            if task.submission_attempted or not task.prepared:
                return None
            if self.history.matching_name(task.name):
                return None
        elif isinstance(task, Job):
            finished_and_saved = (
                self.states.get(task.job_id) in FINAL_STATES and self.slurm.has_results(task, self.results)
            )
            if task not in self.remote_removed and not finished_and_saved:
                return None
            if any(job != task for job in self.history.matching_name(task.name)):
                return None
        else:
            return None
        directory = self.local_directory(task.name)
        if directory:
            resolved = directory.resolve()
            if any(draft is not task and any(source.is_relative_to(resolved) for source in draft.files.values())
                   for draft in self.drafts()):
                return None
        return directory

    def delete_local_files(self):
        task = self.current_task()
        directory = self.deletable_directory(task)
        if directory is None:
            return
        answer = QMessageBox.question(
            self, "Eliminar archivos locales",
            f"¿Mover trabajos/{task.name}/ a la papelera del sistema?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes or self.deletable_directory(task) != directory:
            return
        if not QFile(str(directory)).moveToTrash():
            self.message.setText(f"No se pudo mover {directory} a la papelera.")
            return
        message = f"Archivos locales de «{task.name}» movidos a la papelera."
        if isinstance(task, Job):
            self.local_removed.add(task)
            try:
                self.history.mark_local_removed(task)
            except sqlite3.Error as exc:
                message += f" La lista podría volver a mostrar el trabajo al reiniciar. {exc}"
            self.sync_job_rows()
        else:
            for index in range(self.draft_list.count()):
                if self.draft_list.item(index).data(Qt.ItemDataRole.UserRole) is task:
                    self.draft_list.takeItem(index)
                    break
            if not self.draft_list.count():
                self.add_draft()
        self.show_draft()
        self.message.setText(message)

    def can_cancel(self, task):
        return (
            self.profile is not None
            and isinstance(task, (Job, QueueEntry))
            and CANCELLABLE_ID.fullmatch(task.job_id) is not None
            and any(entry.job_id == task.job_id and entry.state in CANCELLABLE_STATES
                    for entry in self.queue_entries)
            and "cancel_job" not in self.tasks
        )

    def can_delete_remote(self, task):
        return (
            self.profile is not None
            and isinstance(task, Job)
            and task.profile == self.profile
            and self.states.get(task.job_id) in FINAL_STATES
            and task not in self.remote_removed
            and "download" not in self.tasks
            and "delete_remote" not in self.tasks
        )

    def confirm_remote(self, title, message):
        dialog = QMessageBox(self)
        dialog.setWindowTitle(title)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(message)
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return dialog.exec() == QMessageBox.StandardButton.Yes

    def cancel_job(self):
        task = self.current_task()
        profile = self.profile
        if not self.can_cancel(task):
            return
        if not self.confirm_remote(
            "Cancelar en Slurm", f"¿Cancelar «{task.name}» (ID {task.job_id}) en {profile.destination}?"
        ):
            return
        if self.profile != profile or not self.can_cancel(task):
            return

        def finished(_, error):
            self.message.setText(str(error) if error else f"Cancelación solicitada para el trabajo {task.job_id}.")
            self.refresh_status()

        self.dispatch("cancel_job", lambda: self.slurm.cancel(profile, task.job_id), finished)

    def delete_remote_files(self):
        job = self.current_task()
        if not self.can_delete_remote(job):
            return
        saved = self.slurm.has_results(job, self.results)
        note = "Los resultados descargados permanecen en tu Mac." if saved else "Aún no hay resultados descargados para este trabajo."
        if not self.confirm_remote(
            "Borrar archivos del servidor",
            f"¿Borrar definitivamente la carpeta del trabajo {job.job_id} en {job.profile.destination}?\n\n"
            f"{job.directory}\n\n{note}",
        ):
            return
        if not self.can_delete_remote(job):
            return

        def finished(_, error):
            if error:
                self.message.setText(str(error))
            else:
                if self.profile == job.profile:
                    self.remote_removed.add(job)
                    self.update_draft_rows()
                    if self.job_picker.currentData() == job:
                        self.select_job()
                self.message.setText(f"Carpeta borrada del servidor: {job.directory}")
            self.download_next()

        self.dispatch("delete_remote", lambda: self.slurm.delete_remote(job), finished)

    def change_draft_name(self):
        draft = self.current_draft()
        if draft is not None and draft.job_id is None:
            draft.name = self.name.text().strip()
            draft.custom_name = bool(draft.name)
            draft.prepared = None
            draft.error = ""
            self.update_draft_rows()

    def change_script(self):
        draft = self.current_draft()
        if draft is not None:
            choice = self.script.currentText()
            draft.script = Path(choice) if choice else None
            self.update_draft_rows()

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Archivos de la tarea", str(self.last_directory), "Python y shell (*.py *.sh)",
        )
        self.add_paths(paths)

    def add_paths(self, paths):
        draft = self.current_draft()
        incoming = []
        rejected = []
        for selected in paths:
            path = Path(selected).absolute()
            try:
                original = path.resolve(strict=True)
                if not original.is_file() or path.suffix not in (".py", ".sh") or "\n" in str(path):
                    raise ValueError("Archivo inválido.")
            except (OSError, ValueError):
                rejected.append(path.name)
                continue
            incoming.append((path.parent.resolve() / path.name, original))
        if not incoming:
            if rejected:
                self.message.setText("Selecciona archivos .sh o .py válidos.")
            return
        self.last_directory = incoming[0][0].parent
        if draft.anchor is None:
            scripts = [path.parent for path, _ in incoming if path.suffix == ".sh"]
            draft.anchor = scripts[0] if scripts else Path(commonpath([path.parent for path, _ in incoming]))
        for path, original in incoming:
            relative = path.relative_to(draft.anchor) if path.is_relative_to(draft.anchor) else Path(path.name)
            existing = draft.files.get(relative)
            if existing is not None and existing != original:
                rejected.append(relative.as_posix())
            else:
                draft.files[relative] = original
        if draft.script not in draft.files:
            draft.script = next((path for path in draft.files if path.suffix == ".sh"), None)
        self.apply_default_name(draft)
        self.prepare_files()
        self.show_draft()
        if rejected:
            self.message.setText("Archivos inválidos o con una ruta repetida: " + ", ".join(rejected))

    def remove_files(self):
        draft = self.current_draft()
        for item in self.files.selectedItems():
            draft.files.pop(Path(item.text()))
        if draft.script not in draft.files:
            draft.script = next((path for path in draft.files if path.suffix == ".sh"), None)
        self.apply_default_name(draft)
        self.prepare_files()
        if not draft.files:
            draft.anchor = None
        self.show_draft()

    @staticmethod
    def apply_default_name(draft):
        if not draft.custom_name:
            draft.name = next((path.stem for path in draft.files if path.suffix == ".py"), "")

    def prepare_files(self):
        draft = self.current_draft()
        if draft and draft.job_id is None:
            self.prepare_draft(draft)
            self.update_draft_rows()

    def prepare_draft(self, draft):
        draft.prepared = None
        draft.error = ""
        if not draft.name or (not draft.files and draft.workspace.draft is None):
            return
        try:
            validate_name(draft.name)
            if any(other is not draft and other.name.casefold() == draft.name.casefold()
                   for other in self.drafts()):
                raise ValueError("Usa un nombre distinto para cada tarea.")
            if not draft.files and draft.workspace.draft.name != draft.name:
                return
            draft.prepared = draft.workspace.prepare(
                draft.name, draft.files, allow_rename=not draft.submission_attempted,
            )
        except (ValueError, OSError) as exc:
            draft.error = str(exc)

    def submit(self):
        profile = self.profile
        ready = []
        for draft in self.drafts():
            if draft.job_id is None and draft.name and draft.script:
                self.prepare_draft(draft)
                if draft.prepared:
                    plan = Submission(draft.name, draft.prepared, tuple(draft.files), draft.script)
                    ready.append((draft, plan))
        self.update_draft_rows()
        if not ready:
            self.message.setText("Revisa el nombre y los archivos de las tareas marcadas.")
            return
        for draft, _ in ready:
            draft.submission_attempted = True
        self.message.setText(f"Enviando {len(ready)} tarea(s) a {profile.destination}…")

        def send_batch():
            results = []
            for draft, plan in ready:
                try:
                    results.append((draft, self.slurm.submit(profile, plan), None))
                except (ValueError, OSError, RuntimeError) as exc:
                    results.append((draft, None, exc))
            return results

        def finished(results, error):
            if error:
                self.message.setText(str(error))
                return
            jobs = []
            for draft, job, failure in results:
                if failure:
                    draft.error = str(failure)
                else:
                    draft.job_id = job.job_id
                    jobs.append(job)
            self.update_draft_rows()
            failures = len(results) - len(jobs)
            detail = f" · {failures} con error. Selecciónalas para ver el detalle." if failures else ""
            self.message.setText(f"Tareas enviadas: {len(jobs)}{detail}")
            if jobs:
                self.load_jobs(jobs[0])
                self.refresh_status()

        self.dispatch("submit", send_batch, finished)

    def recover(self):
        draft = self.current_draft()
        profile = self.profile
        name = draft.name
        draft.submission_attempted = True
        self.message.setText(f"Buscando el ID de «{name}»…")

        def finished(job, error):
            if error:
                draft.error = str(error)
                self.message.setText(draft.error)
            else:
                draft.error = ""
                draft.job_id = job.job_id
                self.message.setText(f"«{job.name}» registrado con el ID {job.job_id}.")
                self.load_jobs(job)
                self.refresh_status()
            self.update_draft_rows()

        self.dispatch("recover", lambda: self.slurm.recover(profile, name), finished)

    def load_jobs(self, selected=None):
        previous = self.job_picker.currentData()
        selected = selected or previous
        self.jobs = self.history.list(self.profile) if self.profile else []
        self.remote_removed = self.history.removed_remote(self.profile) if self.profile else set()
        self.local_removed = self.history.removed_local(self.profile) if self.profile else set()
        self.job_picker.blockSignals(True)
        self.job_picker.clear()
        for index, job in enumerate(self.jobs):
            self.job_picker.addItem(f"{job.name} · {job.job_id}", job)
            if job == selected:
                self.job_picker.setCurrentIndex(index)
        self.job_picker.blockSignals(False)
        self.sync_job_rows()
        if self.job_picker.currentData() != previous or not self.jobs:
            self.select_job()

    def sync_job_rows(self):
        current = self.current_task()
        with QSignalBlocker(self.draft_list):
            for index in reversed(range(self.draft_list.count())):
                task = self.draft_list.item(index).data(Qt.ItemDataRole.UserRole)
                if not isinstance(task, Draft) or task.job_id:
                    self.draft_list.takeItem(index)
            known_ids = {job.job_id for job in self.jobs}
            external_jobs = [entry for entry in self.queue_entries if entry.job_id not in known_ids]
            visible_jobs = [job for job in self.jobs if job not in self.local_removed]
            for task in [*visible_jobs, *external_jobs]:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, task)
                self.draft_list.addItem(item)
                if current and getattr(current, "job_id", None) == task.job_id:
                    self.draft_list.setCurrentItem(item)
        self.show_draft()

    def select_job(self):
        self.log_generation += 1
        self.offsets = {extension: 0 for extension in self.output}
        self.decoders = {extension: codecs.getincrementaldecoder("utf-8")("replace") for extension in self.output}
        for widget in self.output.values():
            widget.clear()
        self.console_message(self.log_message, "")
        self.update_buttons()
        self.refresh_logs()

    def refresh_logs(self):
        job = self.job_picker.currentData()
        if not job or not self.profile or "log" in self.tasks:
            return
        generation = self.log_generation
        offsets = self.offsets.copy()
        removed = job in self.remote_removed
        if removed and not self.slurm.has_results(job, self.results):
            self.console_message(self.log_message, "La carpeta remota se borró y no hay una copia descargada.")
            return

        def fetch():
            if removed:
                return {
                    extension: self.slurm.read_saved_log(job, self.results, extension, offset)
                    for extension, offset in offsets.items()
                }
            return {
                extension: self.slurm.read_log(job, extension, offset)
                for extension, offset in offsets.items()
            }

        def finished(chunks, error):
            if generation != self.log_generation:
                self.refresh_logs()
                return
            if error:
                self.console_message(self.log_message, str(error))
                return
            for extension, chunk in chunks.items():
                widget = self.output[extension]
                if chunk.reset:
                    widget.clear()
                    self.decoders[extension].reset()
                self.offsets[extension] = chunk.offset
                text = self.decoders[extension].decode(chunk.data)
                if text:
                    bar = widget.verticalScrollBar()
                    previous = bar.value()
                    at_end = previous == bar.maximum()
                    cursor = QTextCursor(widget.document())
                    cursor.movePosition(QTextCursor.MoveOperation.End)
                    cursor.insertText(text)
                    bar.setValue(bar.maximum() if at_end else previous)
            self.console_message(
                self.log_message, "" if any(self.offsets.values()) else "Aún no hay salida en los logs.",
            )

        self.dispatch("log", fetch, finished)

    def refresh_status(self):
        if not self.profile or "status" in self.tasks:
            return
        profile = self.profile
        jobs = self.jobs[:]
        self.console_message(self.status_message, "Consultando Slurm…")

        def finished(status, error):
            if self.profile != profile:
                self.refresh_status()
                return
            if error:
                self.states.clear()
                self.queue_entries = ()
                self.sync_job_rows()
                self.console_message(self.status_message, str(error))
                return
            self.states = status.states
            self.queue_entries = status.queue
            self.download_attempts.clear()
            self.status_output.setPlainText(status.text)
            self.console_message(self.status_message, status.queue_error)
            self.sync_job_rows()
            self.download_next()
            if jobs != self.jobs:
                self.refresh_status()

        self.dispatch("status", lambda: self.slurm.status(profile, jobs, include_queue=True), finished)

    def download_next(self):
        if "download" in self.tasks or "delete_remote" in self.tasks or self.profile is None:
            return
        for job in self.jobs:
            if (self.states.get(job.job_id) in FINAL_STATES and job not in self.download_attempts
                    and job not in self.remote_removed and not self.slurm.has_results(job, self.results)):
                self.download_job(job)
                return

    def download(self):
        job = self.job_picker.currentData()
        if job:
            self.download_job(job)

    def download_job(self, job):
        self.download_attempts.add(job)
        self.message.setText(f"Descargando resultados de «{job.name}» ({job.job_id})…")

        def finished(path, error):
            if error:
                self.message.setText(str(error))
            else:
                self.message.setText(f"Resultados guardados en {path}.")
            self.download_next()

        self.dispatch("download", lambda: self.slurm.download(job, self.results), finished)
