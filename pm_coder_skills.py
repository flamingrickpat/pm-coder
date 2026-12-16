"""Explicit, immutable skill snapshots supplied by an embedding application."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any


_HOST_LOCK = Lock()
_RECEIPT = ".pm-coder-skills.json"
_VIRTUAL_ROOT = "/work/.agents/skills"


def _validate_name(name: str) -> None:
    if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", name)
            or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name)):
        raise ValueError(f"Invalid skill name: {name!r}")


@dataclass(frozen=True)
class SkillText:
    """Full UTF-8 SKILL.md, including any front matter."""

    name: str
    description: str
    content: str
    default: bool = False

    def __post_init__(self) -> None:
        _validate_name(self.name)
        if not self.description.strip() or not self.content.strip():
            raise ValueError(f"Missing skill description or content for {self.name}")
        if type(self.default) is not bool:
            raise TypeError("Skill default must be a boolean")

    @property
    def sha256(self) -> str:
        return sha256(self.content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SkillLibrary:
    """One session's allowlist. Native tools always use the snapshot in memory."""

    identifier: str
    skills: tuple[SkillText, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "skills", tuple(self.skills))
        if not self.identifier.strip():
            raise ValueError("Skill library identifier must not be blank")
        if len({s.name for s in self.skills}) != len(self.skills):
            raise ValueError(f"Duplicate skill name in {self.identifier}")

    def listing(self) -> str:
        return "\n".join(
            f"- {s.name}{' [default]' if s.default else ''}: {s.description}"
            for s in self.skills
        ) or "No skills available."

    def load(self, name: str) -> str:
        for skill in self.skills:
            if skill.name == name:
                return skill.content
        raise ValueError("Unknown skill. Use list_skills to choose an exact name.")

    def manifest(self) -> dict[str, Any]:
        """A reproducibility receipt without the skill bodies."""
        return {
            "identifier": self.identifier,
            "skills": [
                {"name": s.name, "description": s.description, "default": s.default,
                 "sha256": s.sha256}
                for s in self.skills
            ],
        }

    def deploy(self, cwd: Path, bash_machine: Any | None = None) -> None:
        """Refresh only this workspace. Virtual sessions never touch the host."""
        if bash_machine is not None:
            bash_machine.replace_readonly_texts(
                _VIRTUAL_ROOT, {f"{s.name}/SKILL.md": s.content for s in self.skills}
            )
            return
        with _HOST_LOCK:
            self._deploy_host(Path(cwd))

    def _deploy_host(self, cwd: Path) -> None:
        previous = _managed(cwd)
        root = cwd / ".agents" / "skills"
        desired = {root / s.name / "SKILL.md": s for s in self.skills}
        # Check the whole update before touching files. The receipt only grants
        # ownership of individual files whose bytes match the prior deployment.
        for path in previous.keys() | desired.keys():
            _ordinary(path.parent, directory=True)
            if _ordinary(path) and (
                path not in previous or sha256(path.read_bytes()).hexdigest() != previous[path]
            ):
                raise FileExistsError(f"Refusing to overwrite an unmanaged skill: {path}")

        root.mkdir(parents=True, exist_ok=True)
        for path, skill in desired.items():
            path.parent.mkdir(exist_ok=True)
            if previous.get(path) != skill.sha256 or not path.exists():
                _replace(path, skill.content)
        for stale in previous.keys() - desired.keys():
            stale.unlink(missing_ok=True)
            if stale.parent.is_dir() and not any(stale.parent.iterdir()):
                stale.parent.rmdir()
        receipt = {"version": 1, "files": {s.name: s.sha256 for s in self.skills}}
        _replace(root.parent / _RECEIPT, json.dumps(receipt, sort_keys=True))


def _ordinary(path: Path, *, directory: bool = False) -> bool:
    """Reject dangling links, Windows junctions, devices and unexpected types."""
    try:
        attrs = path.lstat()
    except FileNotFoundError:
        return False
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (not expected(attrs.st_mode)
            or getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Unsafe skill deployment path: {path}")
    return True


def _managed(cwd: Path) -> dict[Path, str]:
    agents = cwd / ".agents"
    root = agents / "skills"
    for folder in (cwd, agents, root):
        _ordinary(folder, directory=True)
    receipt = agents / _RECEIPT
    if not _ordinary(receipt):
        return {}
    data = json.loads(receipt.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("version") != 1
            or not isinstance(data.get("files"), dict)):
        raise ValueError(f"Invalid skill deployment receipt: {receipt}")
    files = {}
    for name, digest in data["files"].items():
        _validate_name(name)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid skill digest: {receipt}")
        files[root / name / "SKILL.md"] = digest
    return files


def managed_skill_files(cwd: Path) -> set[Path]:
    """Files to skip during ordinary workspace discovery."""
    return set(_managed(cwd))


def _replace(path: Path, content: str) -> None:
    """Publish complete files atomically without writing through hard links."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content.encode("utf-8"))
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
