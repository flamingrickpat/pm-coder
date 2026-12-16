"""Preserve reasoning blocks from a captured real hosted tool response.

These checks parse and serialize original protocol data without inference.
The separate live file-tool probe establishes real provider execution.
"""
import asyncio
import json
import threading
from pathlib import Path

from openai.types.chat import ChatCompletion
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models import ModelRequestParameters
from pm_coder import Settings, is_openrouter_endpoint, make_model
from pm_coder import ModelRequestPolicy, thinking_body
from pm_coder import build_settings, open_bash_machine_session, open_session
from pm_bash_machine import BashMachine
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel


def test_captured_reasoning_blocks_survive_saved_history(tmp_path):
    source = Path(__file__).parent/'fixtures/openrouter/native-tool-response.json'
    original = json.loads(source.read_text(encoding='utf-8'))
    settings = Settings(cwd=tmp_path, base_url='https://openrouter.ai/api/v1',
        api_key='unused-for-offline-parsing', model=original['model'], mcp_config=None,
        shell_kind='powershell', shell_executable='powershell', shell_timeout=5,
        disable_thinking=False, skill=None, verbose=False, context_window=1000000,
        enable_write=False, workspace_discovery=False, live_test=True)
    model = make_model(settings, 'captured-protocol')
    response = model._process_response(ChatCompletion.model_validate(original))
    saved = ModelMessagesTypeAdapter.dump_json([response])
    restored = ModelMessagesTypeAdapter.validate_json(saved)
    async def replay():
        try:
            return await model._map_messages(restored, ModelRequestParameters())
        finally:
            await model.client.close()
    messages = asyncio.run(replay())
    actual = next(message for message in messages if message['role'] == 'assistant')
    expected = original['choices'][0]['message']
    assert [tool['id'] for tool in actual['tool_calls']] == [tool['id'] for tool in expected['tool_calls']]
    blocks = actual['reasoning_details']
    assert len(blocks) == len(expected['reasoning_details'])
    for original_block, replayed in zip(expected['reasoning_details'], blocks):
        assert all(key in replayed and replayed[key] == value for key, value in original_block.items())
        assert all(key in {'id', 'signature', 'format', 'index'} and value is None
            for key, value in replayed.items() if key not in original_block)


def test_protocol_selection_uses_host_identity():
    assert is_openrouter_endpoint('https://openrouter.ai/api/v1')
    assert not is_openrouter_endpoint('https://openrouter.ai.example.com/api/v1')
    assert not is_openrouter_endpoint('http://127.0.0.1:8080/openrouter.ai')


def test_host_policy_routes_native_and_compaction_clients(tmp_path: Path) -> None:
    class SerialAdmission:
        def __init__(self) -> None:
            self.gate = asyncio.Lock()

        def slot(self, cancel: threading.Event | None = None) -> asyncio.Lock:
            return self.gate

    admission = SerialAdmission()
    policy = ModelRequestPolicy(admission, threading.Event(), 3, openrouter_ignore=("nextbit",))
    settings = build_settings(cwd=tmp_path, base_url="https://openrouter.ai/api/v1", model="qwen",
                              api_key="unused-for-offline-protocol", context_window=86000, workspace_discovery=False,
                              request_policy=policy, enable_thinking=True)
    assert thinking_body(settings) == {"provider": {"ignore": ["nextbit"]}}
    settings.disable_thinking = True
    assert thinking_body(settings) == {"provider": {"ignore": ["nextbit"]}, "reasoning": {"enabled": False}}
    settings.request_policy = ModelRequestPolicy(admission, threading.Event(), 3, openrouter_provider="modal/fp8")
    assert thinking_body(settings)["provider"] == {"only": ["modal/fp8"], "allow_fallbacks": False}
    settings.base_url = "https://openrouter.ai.example/v1"
    assert thinking_body(settings) == {"chat_template_kwargs": {"enable_thinking": False}}


def test_session_owners_close_their_sdk_clients(tmp_path: Path) -> None:
    settings = build_settings(cwd=tmp_path, model="qwen", base_url="http://127.0.0.1:8080/v1",
                              api_key="local", context_window=86000, workspace_discovery=False)

    async def check_lifetimes() -> None:
        sessions = (open_session(settings, run_id="ordinary", log_root=tmp_path),
                    open_bash_machine_session(settings, BashMachine(), run_id="virtual", log_root=tmp_path))
        for session in sessions:
            async with session as opened:
                model = opened.agent.model
                while isinstance(model, WrapperModel):
                    model = model.wrapped
                assert isinstance(model, OpenAIChatModel)
                client = model.client
                assert not client.is_closed()
            assert client.is_closed()

    asyncio.run(check_lifetimes())
