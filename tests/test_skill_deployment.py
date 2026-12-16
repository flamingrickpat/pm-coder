import asyncio
from hashlib import sha256
import json

import pytest

from pm_bash_machine import Access, BashMachine
from pm_coder_skills import SkillLibrary, SkillText, managed_skill_files


def skill(name="graph-search", text="Check café timestamps.\n", *, default=False):
    return SkillText(name, f"Use {name}.", f"---\nname: {name}\n---\n{text}", default)


def test_snapshot_is_immutable_and_lookup_never_reads_from_disk():
    item = skill(default=True)
    entries = [item]
    library = SkillLibrary("memory", entries)
    entries.clear()
    assert library.skills == (item,)
    assert library.load(item.name) == item.content
    assert "graph-search" in library.listing() and "default" in library.listing()
    assert "timestamps" not in library.listing()
    assert library.manifest() == {
        "identifier": "memory",
        "skills": [{"name": item.name, "description": item.description, "default": True,
                    "sha256": sha256(item.content.encode()).hexdigest()}],
    }
    with pytest.raises(ValueError, match="Unknown skill"):
        library.load("../other/SKILL.md")
    with pytest.raises(ValueError, match="Duplicate"):
        SkillLibrary("duplicate", (item, item))


@pytest.mark.parametrize("name", ["", ".", "..", "../escape", "/abs", "C:\\bad", "x:y", "aux", "com1", "A"])
def test_names_are_safe_directory_components(name):
    with pytest.raises(ValueError, match="Invalid skill"):
        skill(name)


def test_host_sync_preserves_unmanaged_files_and_replaces_outdated_skills(tmp_path):
    root = tmp_path / ".agents" / "skills"
    local = root / "local" / "SKILL.md"
    local.parent.mkdir(parents=True)
    local.write_text("unrelated")
    old = skill()
    path = root / old.name / "SKILL.md"
    first = SkillLibrary("original", (old, skill("retire"), skill("remove")))
    first.deploy(tmp_path)
    assert path.read_bytes() == old.content.encode()
    note = root / "retire" / "note.md"
    note.write_text("user-owned")
    new = skill(text="Check names too.\n")
    second = SkillLibrary("new", (new,))
    second.deploy(tmp_path)
    second.deploy(tmp_path)
    assert path.read_bytes() == new.content.encode()
    assert managed_skill_files(tmp_path) == {path}
    assert not (root / "retire" / "SKILL.md").exists()
    assert not (root / "remove").exists()
    assert note.read_text() == "user-owned"
    assert local.read_text() == "unrelated"
    path.unlink()
    second.deploy(tmp_path)
    assert path.read_bytes() == new.content.encode()


def test_foreign_files_block_an_update_before_stale_removal(tmp_path):
    root = tmp_path / ".agents" / "skills"
    SkillLibrary("one", (skill("old"),)).deploy(tmp_path)
    private = root / "mine" / "SKILL.md"
    private.parent.mkdir()
    private.write_text("mine")
    with pytest.raises(FileExistsError):
        SkillLibrary("two", (skill("new"), skill("mine"))).deploy(tmp_path)
    assert (root / "old" / "SKILL.md").exists()
    assert not (root / "new").exists()
    assert private.read_text() == "mine"
    saved = root / "old" / "SKILL.md"
    saved.write_text("hand-edited")
    with pytest.raises(FileExistsError):
        SkillLibrary("empty", ()).deploy(tmp_path)
    assert saved.read_text() == "hand-edited"


def test_stale_cleanup_revalidates_ownership_receipt(tmp_path):
    outside = tmp_path / "outside" / "SKILL.md"
    outside.parent.mkdir()
    outside.write_bytes(b"untouched")
    receipt = tmp_path / ".agents" / ".pm-coder-skills.json"
    receipt.parent.mkdir()
    receipt.write_text(json.dumps({
        "version": 1, "files": {"../../outside": sha256(b"untouched").hexdigest()},
    }))
    with pytest.raises(ValueError, match="Invalid skill name"):
        SkillLibrary("empty", ()).deploy(tmp_path)
    assert outside.read_bytes() == b"untouched"


@pytest.mark.parametrize("entry", [".agents", ".agents/skills", ".agents/skills/graph-search",
                                   ".agents/skills/graph-search/SKILL.md", ".agents/.pm-coder-skills.json"])
def test_deploy_refuses_links_including_dangling_links(tmp_path, entry):
    workspace = tmp_path / "workspace"
    link = workspace / entry
    link.parent.mkdir(parents=True)
    target = tmp_path / "outside"
    try:
        link.symlink_to(target, target_is_directory=not link.suffix)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        # Windows users without symlink privileges can still create junctions.
        import _winapi

        target.mkdir()
        _winapi.CreateJunction(str(target), str(link))
        target.rmdir()
    with pytest.raises(ValueError, match="Unsafe skill"):
        SkillLibrary("memory", (skill(),)).deploy(workspace)
    assert not target.exists()


def test_reused_virtual_machine_has_only_current_readonly_skills(tmp_path):
    machine = BashMachine()
    machine.exec("user", "mkdir -p /work").check()
    machine.add_user("agent", cwd="/work")
    machine.write_text("/work/scratch.md", "workspace")
    root = "/work/.agents/skills"
    first = skill()
    old = f"{root}/{first.name}/SKILL.md"

    async def start(library):
        run = asyncio.run
        library.deploy(tmp_path, machine)
        assert asyncio.run is run  # just-bash must not install nest_asyncio

    asyncio.run(start(SkillLibrary("first", (first,))))
    assert machine.read_binary_as("agent", old) == first.content.encode()
    assert machine.exec("agent", "cat .agents/skills/graph-search/SKILL.md").check().stdout == first.content.strip()
    with pytest.raises(PermissionError):
        machine.write_text_as("agent", old, "bad")
    for command in [f"echo wrong > {old}", f"rm {old}", f"rm -rf {root}",
                    f"echo fake > {root}/forged", f"mkdir {root}/forged"]:
        assert not machine.exec("agent", command).ok
    assert machine.read_text(old) == first.content
    machine.set_access(old, {"agent": Access.N, "user": Access.RW})
    with pytest.raises(PermissionError):
        machine.read_binary_as("agent", old)
    with pytest.raises(PermissionError):
        machine.write_text_as("user", old, "bad")
    machine.exec("agent", f"cd {root}/graph-search").check()
    second = skill("other")
    asyncio.run(start(SkillLibrary("second", (second,))))
    assert not machine.is_file(old)
    with pytest.raises(FileNotFoundError):
        machine.read_binary_as("agent", old)
    assert machine.exec("agent", f"ls {root}").check().stdout == "other"
    assert machine.read_binary_as("agent", f"{root}/other/SKILL.md") == second.content.encode()
    asyncio.run(start(SkillLibrary("empty", ())))
    assert machine.exec("agent", f"ls {root}").check().stdout == ""
    assert machine.read_text("/work/scratch.md") == "workspace"
    assert not (tmp_path / ".agents").exists()


def test_virtual_snapshot_refuses_unrelated_paths(tmp_path):
    machine = BashMachine()
    local = "/work/.agents/skills/local/SKILL.md"
    machine.write_text(local, "local")
    with pytest.raises(FileExistsError):
        SkillLibrary("test", (skill(),)).deploy(tmp_path, machine)
    for path in ("/", "/work/../bad", "relative", "//"):
        with pytest.raises(ValueError):
            machine.replace_readonly_texts(path, {})
    with pytest.raises(ValueError):
        machine.replace_readonly_texts("/root", {"../escape": "body"})
    assert machine.read_text(local) == "local"
