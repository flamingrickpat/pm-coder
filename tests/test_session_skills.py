"""Exercise the actual session store, Pydantic toolsets and virtual shell offline."""

import asyncio
import json

from pydantic_ai import RunContext
from pydantic_ai.usage import RunUsage
import pytest

from pm_bash_machine import BashMachine
import pm_coder as pm


DEFAULT = pm.SkillText("route", "Choose a search.", "Start with a narrow search.", default=True)
GUIDE = pm.SkillText("evidence", "Trace a claim.", "Check the original observation.")
LIBRARY = pm.SkillLibrary("test-memory", (DEFAULT, GUIDE))


def settings(cwd, library=LIBRARY, **options):
    return pm.build_settings(
        cwd=cwd, model="unused", context_window=96000, api_key="", workspace_discovery=False,
        skill_library=library, **options,
    )


def test_native_tools_alone_never_deploy_or_grant_file_access(tmp_path):
    config = settings(tmp_path, enable_write=False)
    store = pm.SessionStore.open(tmp_path, "tool-only", log_root=tmp_path / "logs")
    store.turn_id = "first"
    secret = tmp_path / "private.md"
    secret.write_text("ambient data")
    tools = {tool.name: tool.function for tool in pm.make_skill_tools(config, store)}
    assert set(tools) == {"list_skills", "load_skill"}
    assert tools["list_skills"]() == LIBRARY.listing()
    assert tools["load_skill"](GUIDE.name) == GUIDE.content
    assert "Unknown skill" in tools["load_skill"](str(secret))
    assert not (tmp_path / ".agents").exists()
    receipt = json.loads((store.path / "skill-library.json").read_text())
    assert receipt == LIBRARY.manifest()
    loads = json.loads((store.path / "skill-loads.jsonl").read_text())
    assert (loads["name"], loads["turn_id"]) == (GUIDE.name, "first")
    instructions = pm.skill_instructions(LIBRARY)
    assert DEFAULT.content in instructions and GUIDE.content not in instructions
    assert "list_skills" in instructions and "load_skill" in instructions


def test_new_catalog_is_paired_persisted_and_does_not_count_as_generated_work(tmp_path):
    history = pm.initial_skill_history(LIBRARY, "Locate the source")
    assert pm.has_skill_catalog(history) and len(history) == 3
    assert history[0].parts[0].content == "Locate the source"
    call = history[1].parts[0]
    result = history[2].parts[0]
    assert call.tool_name == result.tool_name == "list_skills"
    assert call.tool_call_id == result.tool_call_id
    assert result.content == LIBRARY.listing()
    assert not pm.has_skill_catalog(history[:-1])
    assert not pm.initial_skill_history(None, "No library")
    assert not pm.initial_skill_history(pm.SkillLibrary("empty", ()), "Empty")
    store = pm.SessionStore.open(tmp_path, "memory", log_root=tmp_path / "logs")
    store.save_messages(history)
    restored = store.load_messages()
    assert pm.has_skill_catalog(restored)
    with pytest.raises(pm.InputTooLarge):
        asyncio.run(pm.compact(settings(tmp_path), restored, 0))
    assert pm.has_skill_catalog(restored)


def test_resume_requires_same_catalog_even_when_only_content_changes(tmp_path):
    logs = tmp_path / "logs"
    original = pm.SessionStore.open(tmp_path, "memory", log_root=logs)
    pm.make_skill_tools(settings(tmp_path), original)
    history = pm.initial_skill_history(LIBRARY, "Recall")
    original.save_messages(history)
    resumed = pm.SessionStore.open(tmp_path, "memory", log_root=logs)
    assert len(pm.make_skill_tools(settings(tmp_path), resumed)) == 2
    changed = pm.SkillText(GUIDE.name, GUIDE.description, "New evidence rule.")
    for replacement in [None, pm.SkillLibrary(LIBRARY.identifier, (DEFAULT, changed)),
                        pm.SkillLibrary("other", LIBRARY.skills)]:
        with pytest.raises(ValueError, match="Skill library changed"):
            pm.make_skill_tools(settings(tmp_path, replacement), resumed)
    legacy = pm.SessionStore.open(tmp_path, "legacy", log_root=logs)
    legacy.save_messages(history[:1])
    assert pm.make_skill_tools(settings(tmp_path, None), legacy) == []
    with pytest.raises(ValueError, match="Cannot add skills"):
        pm.make_skill_tools(settings(tmp_path), legacy)


def test_host_session_private_skill_is_excluded_from_ambient_discovery(tmp_path):
    config = settings(tmp_path)
    local = tmp_path / ".agents" / "skills" / "local-only" / "SKILL.md"
    local.parent.mkdir(parents=True)
    local.write_text("Local workspace skill.")

    async def open_host():
        async with pm.open_session(config, run_id="host", log_root=tmp_path / "logs") as session:
            assert session.discovery.skills == []
            deployed = local.parent.parent / GUIDE.name / "SKILL.md"
            assert deployed.read_text() == GUIDE.content

    asyncio.run(open_host())
    discovered, _ = pm.load_skills(tmp_path)
    paths = {skill.skill_file for skill in discovered}
    assert local in paths
    assert not pm.managed_skill_files(tmp_path).intersection(paths)
    with pytest.raises(ValueError):
        settings(tmp_path, skill=str(local))


def test_virtual_session_exposes_same_guide_through_all_four_routes(tmp_path):
    machine = BashMachine()
    machine.exec("user", "mkdir -p /work").check()
    machine.add_user("reader", cwd="/work")
    path = f".agents/skills/{GUIDE.name}/SKILL.md"

    async def exercise():
        run = asyncio.run
        async with pm.open_bash_machine_session(
            settings(tmp_path), machine, user="reader", log_root=tmp_path / "logs", run_id="virtual",
        ) as session:
            ctx = RunContext(deps=None, model=session.agent.model, usage=RunUsage())
            toolset = next(t for t in session.agent.toolsets if isinstance(t, pm.SnapshotToolset))
            available = await toolset.get_tools(ctx)

            async def invoke(tool_name, **args):
                return await toolset.call_tool(tool_name, args, ctx, available[tool_name])

            assert await invoke("list_skills") == LIBRARY.listing()
            assert await invoke("load_skill", name=GUIDE.name) == GUIDE.content
            assert GUIDE.content in await invoke("read", path=path)
            assert GUIDE.content in await invoke("bash", command=f"cat {path}")
            assert not json.loads(await invoke("write", path=path, content="forged"))["success"]
            assert "exit_code: 0" not in await invoke("bash", command=f"rm {path}")
            assert GUIDE.content in await invoke("read", path=path)
        assert asyncio.run is run

    asyncio.run(exercise())
    assert not (tmp_path / ".agents").exists()
