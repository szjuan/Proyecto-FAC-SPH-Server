"""Registro local de los trabajos enviados desde la aplicación."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import sqlite3

from .ssh import Profile


@dataclass(frozen=True)
class Job:
    profile: Profile
    name: str
    job_id: str

    @property
    def directory(self):
        return PurePosixPath(self.profile.root) / self.name

    def log_name(self, extension):
        return f"slurm-{self.job_id}.{extension}"


class History:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    host TEXT NOT NULL, user TEXT NOT NULL, root TEXT NOT NULL,
                    name TEXT NOT NULL, job_id TEXT NOT NULL,
                    sent_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (host, user, root, name)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS removed_remote_directories (
                    host TEXT NOT NULL, user TEXT NOT NULL, root TEXT NOT NULL,
                    name TEXT NOT NULL, job_id TEXT NOT NULL,
                    PRIMARY KEY (host, user, root, name, job_id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS removed_local_directories (
                    host TEXT NOT NULL, user TEXT NOT NULL, root TEXT NOT NULL,
                    name TEXT NOT NULL, job_id TEXT NOT NULL,
                    PRIMARY KEY (host, user, root, name, job_id)
                )
            """)

    def save(self, job):
        profile = job.profile
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                INSERT INTO jobs (host, user, root, name, job_id)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (host, user, root, name) DO UPDATE SET
                    job_id = excluded.job_id, sent_at = CURRENT_TIMESTAMP
                WHERE jobs.job_id != excluded.job_id
            """, (profile.host, profile.user, profile.root, job.name, job.job_id))

    def list(self, profile):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""
                SELECT name, job_id FROM jobs WHERE host = ? AND user = ? AND root = ?
                ORDER BY sent_at DESC, rowid DESC
            """, (profile.host, profile.user, profile.root)).fetchall()
        return [Job(profile, name, job_id) for name, job_id in rows]

    def matching_name(self, name):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT host, user, root, name, job_id FROM jobs").fetchall()
        return [
            Job(Profile(host, user, root), saved_name, job_id)
            for host, user, root, saved_name, job_id in rows
            if saved_name.casefold() == name.casefold()
        ]

    def mark_remote_removed(self, job):
        profile = job.profile
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                INSERT OR IGNORE INTO removed_remote_directories (host, user, root, name, job_id)
                VALUES (?, ?, ?, ?, ?)
            """, (profile.host, profile.user, profile.root, job.name, job.job_id))

    def removed_remote(self, profile):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""
                SELECT name, job_id FROM removed_remote_directories
                WHERE host = ? AND user = ? AND root = ?
            """, (profile.host, profile.user, profile.root)).fetchall()
        return {Job(profile, name, job_id) for name, job_id in rows}

    def mark_local_removed(self, job):
        profile = job.profile
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                INSERT OR IGNORE INTO removed_local_directories (host, user, root, name, job_id)
                VALUES (?, ?, ?, ?, ?)
            """, (profile.host, profile.user, profile.root, job.name, job.job_id))

    def removed_local(self, profile):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""
                SELECT name, job_id FROM removed_local_directories
                WHERE host = ? AND user = ? AND root = ?
            """, (profile.host, profile.user, profile.root)).fetchall()
        return {Job(profile, name, job_id) for name, job_id in rows}
