"""Copias locales de los archivos seleccionados para una tarea."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .slurm import validate_name


class Workspace:
    def __init__(self, root: Path):
        self.root = root
        self.draft = None
        self.copied = {}

    def prepare(self, name, files, *, allow_rename=False):
        validate_name(name)
        if any(path.is_absolute() or ".." in path.parts or path.suffix not in (".sh", ".py")
               for path in files):
            raise ValueError("Los archivos deben tener rutas relativas .sh o .py.")
        target = self.root.resolve() / name

        if not target.is_symlink() and files and all(
            (target / relative).resolve() == source for relative, source in files.items()
        ):
            return target
        if target == self.draft:
            self.update_draft(target, files)
            return target
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"Ya existe trabajos/{name}/. Selecciona sus archivos para reutilizarla "
                "o escribe otro nombre."
            )
        if (allow_rename and self.draft and files and files == self.copied
                and not self.draft.is_symlink() and self.draft.is_dir()):
            self.draft.rename(target)
            self.draft = target
            return target

        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".preparando-", dir=self.root) as temporary:
            staged = Path(temporary).resolve()
            for relative, source in files.items():
                self.copy_file(source, staged, relative)
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Ya existe {target}.")
            staged.rename(target)
        self.draft = target
        self.copied = dict(files)
        return target

    def update_draft(self, target, files):
        if target.is_symlink() or not target.is_dir():
            raise ValueError(f"La carpeta preparada ya no está disponible ({target}).")
        for relative, source in files.items():
            if relative not in self.copied:
                self.copy_file(source, target, relative)
                self.copied[relative] = source
            elif self.copied[relative] != source:
                raise ValueError(f"Quita primero el archivo anterior ({relative}).")
        for relative in self.copied.keys() - files.keys():
            path = target / relative
            if not path.parent.resolve().is_relative_to(target):
                raise ValueError(f"La ruta cambió fuera del trabajo ({relative}).")
            path.unlink(missing_ok=True)
            del self.copied[relative]

    @staticmethod
    def copy_file(source, destination, relative):
        target = destination / relative
        if not target.parent.resolve().is_relative_to(destination.resolve()):
            raise ValueError(f"La ruta cambió fuera del trabajo ({relative}).")
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as original, target.open("xb") as copy:
            try:
                shutil.copyfileobj(original, copy)
                copy.flush()
                shutil.copymode(source, target)
            except OSError:
                target.unlink()
                raise
