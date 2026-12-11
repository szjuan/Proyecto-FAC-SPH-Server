"""Prueba local del flujo real de comandos con un transporte y Slurm simulados."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import time
import unittest

from hpc_gui.history import History
from hpc_gui.slurm import Slurm, Submission
from hpc_gui.ssh import Profile, SSHError
from hpc_gui.workspace import Workspace


class LocalCluster:
    def __init__(self, binaries):
        binaries.mkdir()
        self.cancel_file = binaries / "cancelled"
        self.env = {**os.environ, "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}",
                    "FAKE_CANCEL_FILE": str(self.cancel_file)}
        self.lose_receipt = False
        self.submissions = 0
        fixtures = {
            "sbatch": """
                set -eu
                for arg in "$@"; do
                    case "$arg" in
                        --chdir=*) test "${arg#*=}" = "$PWD";;
                        --job-name=*) name="${arg#*=}";;
                        --output=*) out="${arg#*=}";;
                        --error=*) err="${arg#*=}";;
                        ./*) test -f "$arg"; script="$arg";;
                    esac
                done
                test "$name" = "${PWD##*/}"
                test "$PYTHONUNBUFFERED" = "1"
                id=$FAKE_SLURM_JOB_ID
                bash "$script" > "${out//%j/$id}" 2> "${err//%j/$id}"
                printf '%s;demo\n' "$id"
            """,
            "sacct": """
                parsable=false
                while (( $# )); do
                    case "$1" in
                        -j) ids=$2; shift;;
                        -P) parsable=true;;
                    esac
                    shift
                done
                if ! $parsable; then
                    printf 'JobID JobName Elapsed NCPUs NNodes TotalCPU CPUTime State\n'
                fi
                for id in ${ids//,/ }; do
                    state=COMPLETED
                    if [[ ",$FAKE_FAILED_IDS," == *",$id,"* ]]; then state=FAILED; fi
                    if $parsable; then
                        printf '%s|%s\n' "$id" "$state"
                    else
                        printf '%s ejemplo 00:00:01 1 1 00:00:01 00:00:01 %s\n' "$id" "$state"
                    fi
                done
            """,
            "squeue": """
                raw=false
                if [[ " $* " == *" --noheader "* ]]; then raw=true; fi
                for arg in "$@"; do
                    if [[ "$arg" == "--user=operador" ]]; then
                        if ! $raw; then printf 'JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)\n'; fi
                        while IFS= read -r line; do
                            [[ -n "$line" ]] || continue
                            if [[ -f "$FAKE_CANCEL_FILE" ]] && grep -Fqx -- "${line%%|*}" "$FAKE_CANCEL_FILE"; then
                                continue
                            fi
                            if $raw; then
                                printf '%s\n' "$line"
                            else
                                IFS='|' read -r job_id state name <<< "$line"
                                printf '%s operativa %s operador %s 00:01 1 nodo\n' "$job_id" "$name" "$state"
                            fi
                        done <<< "$FAKE_QUEUE_ROWS"
                        exit 0
                    fi
                done
                exit 1
            """,
            "scancel": """
                test "$#" -eq 1 || exit 1
                printf '%s\n' "$1" >> "$FAKE_CANCEL_FILE"
            """,
            "sstat": """
                printf 'JobID NTasks AveCPU AveRSS MaxRSS\n'
                printf '731.batch 1 00:00:01 128K 256K\n'
            """,
        }
        for name, body in fixtures.items():
            self.executable(binaries / name, "#!/bin/bash\n" + dedent(body))
        self.executable(binaries / "stat", f"#!{sys.executable}\n" + dedent("""
            import os
            import sys
            print(os.path.getsize(sys.argv[-1]))
        """))
        self.executable(binaries / "dd", f"#!{sys.executable}\n" + dedent("""
            import sys
            options = dict(arg.split("=", 1) for arg in sys.argv[1:])
            with open(options["if"], "rb") as source:
                source.seek(int(options["skip"]))
                sys.stdout.buffer.write(source.read(int(options["count"])))
        """))

    @staticmethod
    def executable(path, contents):
        path.write_text(contents, encoding="utf-8")
        path.chmod(0o755)

    def connect(self, profile, terminal):
        code = terminal.run(["bash", "-c", dedent("""
            printf 'Fingerprint de prueba. Continue connecting (yes/no)? '
            IFS= read -r answer < /dev/tty
            test "$answer" = "yes" || exit 1
            printf '\nPassword: '
            IFS= read -r answer < /dev/tty
            test "$answer" = "clave de prueba"
        """)], timeout=8)
        if code:
            raise SSHError("El servidor simulado rechazó la respuesta.")

    def run(self, profile, command, *, source=None, target=None, timeout=30, check=True):
        result = subprocess.run(
            ["bash", "-c", command],
            env={**self.env, "FAKE_SLURM_JOB_ID": str(731 + self.submissions)},
            stdin=source if source is not None else subprocess.DEVNULL,
            stdout=target if target is not None else subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=timeout,
        )
        if "id=$(sbatch " in command and not result.returncode:
            self.submissions += 1
            if self.lose_receipt:
                raise SSHError("Conexión simulada interrumpida.")
        if check and result.returncode:
            raise SSHError(result.stderr.decode().strip())
        return result


class FlowTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.remote = self.base / "raíz remota 'FAC'"
        self.remote.mkdir()
        self.folder = self.base / "local"
        (self.folder / "src").mkdir(parents=True)
        (self.folder / "run.sh").write_bytes(
            b"#!/bin/bash\r\nmkdir -p resultados/731/campos .cache\r\n"
            b"printf 'datos' > resultados/731/campos/malla.xdmf\r\n"
            b"touch .cache/temporal\r\nexec python3 src/task.py\r\n"
        )
        (self.folder / "src" / "task.py").write_text(
            'import sys\nprint("Paso uno")\nprint("Diagnóstico", file=sys.stderr)\n',
            encoding="utf-8",
        )
        self.plan = Submission(
            "prueba inicial", self.folder, (Path("run.sh"), Path("src/task.py")), Path("run.sh"),
        )
        self.profile = Profile("simulado", "operador", str(self.remote))
        self.cluster = LocalCluster(self.base / "bin")
        self.db = self.base / ".hpc_gui" / "jobs.sqlite3"
        self.history = History(self.db)
        self.service = Slurm(self.cluster, self.history)

    def test_submission_status_live_logs_and_download(self):
        job = self.service.submit(self.profile, self.plan)
        self.assertEqual(History(self.db).list(self.profile), [job])
        self.assertTrue((Path(job.directory) / "src" / "task.py").is_file())
        status = self.service.status(self.profile, [job])
        self.assertEqual(status.states, {"731": "COMPLETED"})
        self.assertIn("Consulta:", status.text)
        self.assertIn("AveRSS", status.text)

        first = self.service.read_log(job, "out", 0)
        self.assertEqual(first.data, b"Paso uno\n")
        with (Path(job.directory) / job.log_name("out")).open("ab") as live:
            live.write(b"Paso dos\n")
        delta = self.service.read_log(job, "out", first.offset)
        self.assertEqual(delta.data, b"Paso dos\n")
        destination = self.base / "resultados"
        target = self.service.download(job, destination)
        self.assertEqual(target, destination / self.plan.name)
        self.assertEqual((target / job.log_name("err")).read_text(), "Diagnóstico\n")
        self.assertEqual((target / "resultados/731/campos/malla.xdmf").read_text(), "datos")
        self.assertFalse((target / "run.sh").exists())
        self.assertFalse((target / "src/task.py").exists())
        self.assertFalse((target / ".cache").exists())
        self.assertEqual(self.service.download(job, destination), target)

    def test_stage_files_and_reopen_without_overwriting_existing_folder(self):
        workspace = Workspace(self.base / "trabajos")
        files = {path: (self.folder / path).resolve() for path in self.plan.files}
        first = workspace.prepare(self.plan.name, {self.plan.script: files[self.plan.script]})
        self.assertEqual(first, (self.base / "trabajos" / self.plan.name).resolve())
        self.assertTrue((first / "run.sh").is_file())
        self.assertFalse((first / "src/task.py").exists())
        workspace.prepare(self.plan.name, files)
        self.assertTrue((first / "src/task.py").is_file())
        python_file = Path("src/task.py")
        workspace.prepare(self.plan.name, {python_file: files[python_file]})
        self.assertFalse((first / "run.sh").exists())
        self.assertTrue((self.folder / "run.sh").is_file())
        reopened = Workspace(self.base / "trabajos")
        with self.assertRaises(FileExistsError):
            reopened.prepare(self.plan.name, files)
        self.assertEqual(reopened.prepare(self.plan.name, {python_file: first / python_file}), first)

    def test_existing_folder_is_not_reused(self):
        job = self.service.submit(self.profile, self.plan)
        log = Path(job.directory) / job.log_name("out")
        original = log.read_bytes()
        with self.assertRaisesRegex(SSHError, "carpeta nueva"):
            self.service.submit(self.profile, self.plan)
        self.assertEqual(log.read_bytes(), original)
        self.assertEqual(self.cluster.submissions, 1)

    def test_recovers_from_lost_reply_without_duplicate_submission(self):
        self.cluster.lose_receipt = True
        with self.assertRaisesRegex(SSHError, "Recuperar ID"):
            self.service.submit(self.profile, self.plan)
        self.assertEqual(self.history.list(self.profile), [])
        restored = self.service.recover(self.profile, self.plan.name)
        self.assertEqual(restored.job_id, "731")
        self.assertEqual(self.cluster.submissions, 1)
        self.assertEqual(self.history.list(self.profile), [restored])

    def test_remote_deletion_rechecks_slurm_and_the_folder_receipt(self):
        job = self.service.submit(self.profile, self.plan)
        directory = Path(job.directory)
        receipt = directory / ".hpc-gui-job-id"
        neighbor = self.remote / "otro trabajo"
        neighbor.mkdir()
        self.cluster.env["FAKE_QUEUE_ROWS"] = "731|RUNNING|prueba inicial\n"
        with self.assertRaisesRegex(SSHError, "aún no confirma"):
            self.service.delete_remote(job)
        self.service.cancel(self.profile, job.job_id)
        self.assertTrue(directory.is_dir())
        self.assertEqual(self.cluster.cancel_file.read_text(), "731\n")
        with self.assertRaisesRegex(SSHError, "ya no está activo"):
            self.service.cancel(self.profile, job.job_id)
        with self.assertRaises(ValueError):
            self.service.cancel(self.profile, "731 732")

        destination = self.base / "resultados"
        saved = self.service.download(job, destination)
        receipt.write_text("999\n")
        with self.assertRaisesRegex(SSHError, "comprobante"):
            self.service.delete_remote(job)
        self.assertTrue(directory.is_dir())
        receipt.write_text("731\n")
        self.service.delete_remote(job)
        self.assertFalse(directory.exists())
        self.assertTrue(neighbor.is_dir())
        self.assertTrue((saved / "slurm-731.out").is_file())
        self.assertEqual(History(self.db).removed_remote(self.profile), {job})
        self.assertEqual(self.history.list(self.profile), [job])
        with self.assertRaisesRegex(ValueError, "nombre nuevo"):
            self.service.submit(self.profile, self.plan)

    def test_gui_flow(self):
        from unittest.mock import patch
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from hpc_gui.gui import MainWindow

        self.cluster.env["FAKE_QUEUE_ROWS"] = "800|RUNNING|trabajo desde terminal\n801|PENDING|trabajo en cola\n"
        self.app = QApplication.instance() or QApplication([])
        window = MainWindow(self.service, self.history, self.base)
        self.addCleanup(window.close)
        self.addCleanup(window.pool.waitForDone)
        self.addCleanup(window.cancel_ssh)

        def wait_for(predicate):
            deadline = time.monotonic() + 10
            while not predicate():
                self.assertLess(time.monotonic(), deadline, window.message.text())
                self.app.processEvents()
                time.sleep(0.01)

        def select_row(fragment):
            for index in range(window.draft_list.count()):
                if fragment in window.draft_list.item(index).text():
                    window.draft_list.setCurrentRow(index)
                    return
            self.fail(f"Fila ausente: {fragment}")

        window.show()
        window.host.setText(self.profile.host)
        window.user.setText(self.profile.user)
        window.root.setText(self.profile.root)
        window.connect_button.click()
        wait_for(lambda: "Continue connecting" in window.ssh_console.toPlainText())
        window.cancel_connection.click()
        wait_for(lambda: not window.tasks)
        self.assertIn("cancelada", window.message.text())
        self.assertIsNone(window.profile)

        window.connect_button.click()
        wait_for(lambda: "Continue connecting" in window.ssh_console.toPlainText())
        window.ssh_response.setText("yes")
        window.send_response.click()
        wait_for(lambda: "Password:" in window.ssh_console.toPlainText())
        window.ssh_response.setText("clave de prueba")
        self.assertNotIn("clave de prueba", window.ssh_response.displayText())
        window.ssh_response.returnPressed.emit()
        wait_for(lambda: window.profile == self.profile and not window.tasks)
        self.assertEqual(window.ssh_response.text(), "")
        self.assertNotIn("clave de prueba", window.ssh_console.toPlainText())
        window.monitor_tabs.setCurrentWidget(window.queue_tab)
        wait_for(lambda: not window.tasks)
        self.assertIn("JOBID PARTITION", window.queue_console.toPlainText())
        self.assertIn("800 operativa trabajo desde terminal", window.queue_console.toPlainText())
        window.monitor_tabs.setCurrentIndex(0)
        self.cluster.env["FAKE_QUEUE_ROWS"] += "802|PENDING|nuevo desde terminal\n"
        window.monitor_tabs.setCurrentWidget(window.queue_tab)
        wait_for(lambda: not window.tasks)
        self.assertIn("802 operativa nuevo desde terminal", window.queue_console.toPlainText())
        window.monitor_tabs.setCurrentIndex(0)
        select_row("800 · En proceso")
        self.assertFalse(window.delete_files_button.isEnabled())
        select_row("801 · En cola")
        self.cluster.env["FAKE_QUEUE_ROWS"] = "800|RUNNING|trabajo desde terminal\n801|RUNNING|trabajo en cola\n"
        window.refresh_status()
        wait_for(lambda: not window.tasks)
        self.assertIn("801 · En proceso", window.draft_list.currentItem().text())
        self.assertTrue(window.cancel_job_button.isEnabled())
        self.assertFalse(window.delete_remote_button.isEnabled())
        with patch.object(window, "confirm_remote", return_value=False):
            window.cancel_job_button.click()
        self.assertFalse(self.cluster.cancel_file.exists())
        with patch.object(window, "confirm_remote", return_value=True):
            window.cancel_job_button.click()
            wait_for(lambda: not window.tasks)
        self.assertEqual(self.cluster.cancel_file.read_text(), "801\n")

        window.draft_list.setCurrentRow(0)
        window.add_paths(str(self.folder / path) for path in self.plan.files)
        self.assertEqual(window.name.text(), "task")
        self.assertTrue((self.base / "trabajos/task/run.sh").is_file())
        window.name.setText(self.plan.name)
        window.name.editingFinished.emit()
        self.assertFalse((self.base / "trabajos/task").exists())
        local = self.base / "trabajos" / self.plan.name
        self.assertTrue((local / "run.sh").is_file())
        self.assertTrue((local / "src/task.py").is_file())
        (self.folder / "src/task.py").write_text('raise RuntimeError("original modificado")\n')
        for number in (2, 3):
            source = self.base / f"origen-{number}"
            source.mkdir()
            (source / "run.sh").write_text("#!/bin/bash\nexec python3 task.py\n")
            (source / "task.py").write_text(f'print("Tarea {number}")\n')
            window.new_button.click()
            window.name.setText(f"Tarea {number}")
            window.add_paths([source / "run.sh", source / "task.py"])
            self.assertIn(f"Tarea {number}", (self.base / f"trabajos/Tarea {number}/task.py").read_text())
        window.draft_list.setCurrentRow(0)
        self.assertEqual(window.name.text(), self.plan.name)
        self.assertEqual(window.files.item(1).text(), "src/task.py")
        self.assertEqual(self.cluster.submissions, 0)
        self.assertTrue(window.submit_button.isEnabled())
        window.submit_button.click()
        wait_for(lambda: window.download_button.isEnabled() and not window.tasks)
        self.assertIn("Paso uno", window.output["out"].toPlainText())
        self.assertIn("Diagnóstico", window.output["err"].toPlainText())
        self.assertIn("COMPLETED", window.status_output.toPlainText())
        result = self.base / "resultados" / self.plan.name
        self.assertTrue((result / "resultados/731/campos/malla.xdmf").is_file())
        self.assertTrue((result / "slurm-731.out").is_file())
        self.assertEqual(self.cluster.submissions, 3)
        self.assertEqual({job.job_id for job in self.history.list(self.profile)}, {"731", "732", "733"})
        self.assertIn("Tarea 2", (self.base / "resultados/Tarea 2/slurm-732.out").read_text())
        self.assertIn("Tarea 3", (self.base / "resultados/Tarea 3/slurm-733.out").read_text())
        self.assertIn("Resultados guardados", window.message.text())
        self.cluster.env["FAKE_FAILED_IDS"] = "732"
        window.refresh_status()
        wait_for(lambda: not window.tasks)
        select_row("732 · Fallido")
        self.assertTrue(window.delete_files_button.isEnabled())
        select_row("731 · Completado")
        completed_icon = window.draft_list.currentItem().icon().cacheKey()
        self.assertTrue(window.delete_files_button.isEnabled())
        self.assertFalse(window.cancel_job_button.isEnabled())
        self.assertTrue(window.delete_remote_button.isEnabled())
        with patch.object(window, "confirm_remote", return_value=True):
            window.delete_remote_button.click()
            wait_for(lambda: not window.tasks)
        self.assertTrue(local.is_dir())
        self.assertFalse((self.remote / self.plan.name).exists())
        self.assertFalse(window.delete_remote_button.isEnabled())
        self.assertIn("731 · Borrado del servidor", window.draft_list.currentItem().text())
        self.assertNotEqual(completed_icon, window.draft_list.currentItem().icon().cacheKey())
        self.assertIn("Paso uno", window.output["out"].toPlainText())

        trash = self.base / "papelera simulada"
        trash.mkdir()

        def move_to_trash(filename):
            path = Path(filename)
            path.rename(trash / path.name)
            return True

        with patch("hpc_gui.gui.QFile") as qt_file, patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ):
            qt_file.return_value.moveToTrash.side_effect = lambda: move_to_trash(qt_file.call_args.args[0])
            window.delete_files_button.click()
            self.assertFalse(local.exists())
            self.assertTrue((trash / local.name / "run.sh").is_file())
            self.assertTrue((result / "slurm-731.out").is_file())
            window.load_jobs()
            self.assertFalse(any(
                " · 731 · " in window.draft_list.item(index).text()
                for index in range(window.draft_list.count())
            ))
            self.assertEqual({job.job_id for job in History(self.db).removed_local(self.profile)}, {"731"})
            self.assertEqual(window.job_picker.currentData().job_id, "731")

            window.new_button.click()
            window.name.setText("borrador sin enviar")
            window.add_paths([self.base / "origen-2/run.sh", self.base / "origen-2/task.py"])
            self.assertTrue(window.delete_files_button.isEnabled())
            window.delete_files_button.click()
            self.assertTrue((trash / "borrador sin enviar/run.sh").is_file())
            self.assertTrue((self.base / "origen-2/run.sh").is_file())


if __name__ == "__main__":
    unittest.main()
