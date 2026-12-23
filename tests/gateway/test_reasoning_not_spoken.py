"""A displayed reasoning block stays in the chat and out of the spoken reply (#109576).

With ``show_reasoning`` on, the gateway puts the reasoning block at the top of the reply, and every
speech path reads that text: the adapter's auto-TTS (voice input), the runner's voice reply (typed
input) and the realtime voice hand-off. The turn runs on a restored copy of the adapter's event, so
what to leave out of speech must reach the event the adapter speaks from. Real GatewayRunner,
admission and base delivery; the model run, the speech engine and the platform adapter are stubbed.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from persistence_assembly import close_stores_under
from tests.gateway.test_command_bypass_active_session import _StubAdapter
from tests.waiting import async_wait_until

REASONING, ANSWER = 'Weigh the options first.', 'The answer is 42.'


async def _turn(tmp_path, monkeypatch, path, style='subtext', **result):
    """Run one turn in a chat with ``/voice tts``; return (the reply shown in the chat, texts spoken)."""
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    display = {'show_reasoning': True, 'platforms': {'discord': {'reasoning_style': style}}}
    monkeypatch.setattr('gateway.run._load_gateway_config', lambda *_a, **_k: {'display': display})
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.DISCORD)
    adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}
    sent, spoken = [], []

    async def send(chat_id, content, **_kwargs):
        sent.append(content)
        return SendResult(success=True, message_id=str(len(sent)))

    def text_to_speech(text, output_path, **_kwargs):
        spoken.append(text)
        Path(output_path).write_bytes(b'audio')
        return json.dumps({'success': True, 'file_path': output_path})

    async def run_agent(**_kwargs):
        return {'final_response': ANSWER, 'last_reasoning': REASONING, 'messages': [], 'tools': [],
                'history_offset': 0, 'last_prompt_tokens': 0, **result}

    monkeypatch.setattr(adapter, 'send', send)
    monkeypatch.setattr(adapter, 'send_voice', AsyncMock(return_value=SendResult(success=True, message_id='v')))
    monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', text_to_speech)
    monkeypatch.setattr('tools.tts_tool.check_tts_requirements', lambda: True)
    monkeypatch.setattr(runner, '_run_agent', run_agent)
    if path == 'realtime':
        def on_turn_complete(_task, reply, *, interrupted):
            spoken.append(reply)
            return True
        live = SimpleNamespace(alive=True, config=SimpleNamespace(discord_text_mirror=True))
        controller = SimpleNamespace(session=live, on_turn_complete=on_turn_complete)
        monkeypatch.setattr(runner, '_voice_realtime_controller_for_event', lambda _event: controller)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='voice')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='123', chat_type='dm', user_id='42', user_name='alice')
    runner._apply_voice_mode(adapter, runner._voice_key_for_source(source), source.chat_id, 'all')
    try:
        await adapter.handle_message(MessageEvent(
            text='question', source=source, message_id='m1', voice_consult=path == 'realtime',
            message_type=MessageType.VOICE if path == 'voice' else MessageType.TEXT))
        await async_wait_until(lambda: sent and not adapter._background_tasks, timeout=20, what='the reply')
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
    return sent[-1], spoken  # a first-contact notice may precede the reply


@pytest.mark.asyncio
@pytest.mark.parametrize('style', ['subtext', 'code'])
@pytest.mark.parametrize('path', ['voice', 'typed', 'realtime'])
async def test_only_the_answer_is_spoken(tmp_path, monkeypatch, path, style):
    shown, spoken = await _turn(tmp_path, monkeypatch, path, style)

    assert spoken == [ANSWER]
    assert REASONING in shown and shown.endswith(ANSWER)


@pytest.mark.asyncio
@pytest.mark.parametrize('result', [
    pytest.param({'final_response': f'{ANSWER}\n[[as_document]]'}, id='directive in the answer'),
    pytest.param({'last_reasoning': 'See ![a chart](https://example.com/a.png).'}, id='image in the reasoning'),
])
async def test_attachment_extraction_does_not_change_a_voice_reply(tmp_path, monkeypatch, result):
    """Extraction edits the text the adapter speaks from, in the answer or in the block itself."""
    _shown, spoken = await _turn(tmp_path, monkeypatch, 'voice', **result)

    assert spoken == [ANSWER]


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['voice', 'typed'])
async def test_a_failed_turns_notice_is_spoken_without_the_reasoning(tmp_path, monkeypatch, path):
    """The notice is appended to the stripped reply: trailing spaces must not bring the block back."""
    shown, spoken = await _turn(tmp_path, monkeypatch, path,
                                final_response=f'{ANSWER}  \n', failed=True, error='provider error')

    assert REASONING in shown and len(spoken) == 1
    assert REASONING not in spoken[0] and 'Reasoning' not in spoken[0]
    assert spoken[0].startswith(ANSWER) and len(spoken[0]) > len(ANSWER)  # the notice is heard too
