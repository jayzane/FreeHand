"""`freehand acp`: the ACP agent an editor drives, offline against scripted fake providers."""
from __future__ import annotations

import asyncio
import base64
import sys
import threading
import time

import pytest

pytest.importorskip("acp", reason="the ACP SDK is an optional dependency (`pip install 'freehand-ai[acp]'`)")

from acp.schema import TextContentBlock  # noqa: E402

from fakes import FakeResponses, call, say  # noqa: E402
from freehand import session, ui  # noqa: E402
from freehand.acp import options  # noqa: E402
from freehand.acp.agent import FreehandAcpAgent  # noqa: E402
from freehand.runtime.agent import Agent  # noqa: E402

MODELS = ["provider/model-a", "provider/model-b"]


class Conn:
    """The client end: what the agent would send over the pipe."""

    def __init__(self) -> None:
        self.updates: list = []

    async def session_update(self, session_id: str, update, **kwargs) -> None:
        assert session_id
        self.updates.append(update)

    def kinds(self) -> list[str]:
        return [update.session_update for update in self.updates]

    def text(self) -> str:
        return "".join(u.content.text for u in self.updates if u.session_update == "agent_message_chunk")


@pytest.fixture
def models(monkeypatch):
    """Discovery is a network call; the models are what it would have found."""
    monkeypatch.setattr(ui, "offered_models", lambda cfg: list(MODELS))
    session.save_setting("model", MODELS[0])            # the session starts on one of them, as a real one would
    return MODELS


@pytest.fixture
def agent(tmp_path, models, monkeypatch):
    monkeypatch.setattr(Agent, "credentials", lambda self, force_refresh=False: ("test-key", "api_key"))
    session.set_trust(tmp_path, True)
    instance = FreehandAcpAgent()
    conn = Conn()
    instance.on_connect(conn)
    return instance, conn, tmp_path


def run(coro):
    return asyncio.run(coro)


def by_id(config_options):
    return {option.id: option for option in config_options}


def test_a_new_session_advertises_its_models_and_efforts(agent):
    instance, _, cwd = agent

    async def scenario():
        return await instance.new_session(cwd=str(cwd))

    response = run(scenario())
    found = by_id(response.config_options)
    assert list(found) == [options.MODEL, options.EFFORT]
    assert found[options.MODEL].category == "model"
    assert [choice.value for choice in found[options.MODEL].options] == MODELS
    assert found[options.MODEL].current_value == MODELS[0]
    effort = found[options.EFFORT]
    assert effort.category == "thought_level"
    assert effort.current_value == "high"
    assert [choice.value for choice in effort.options] == ["low", "medium", "high", "xhigh", "max"]


def test_a_choice_is_remembered_saved_and_announced(agent):
    instance, conn, cwd = agent

    async def scenario():
        response = await instance.new_session(cwd=str(cwd))
        switched = await instance.set_config_option(options.MODEL, response.session_id, MODELS[1])
        return response, switched

    response, switched = run(scenario())
    assert by_id(switched.config_options)[options.MODEL].current_value == MODELS[1]
    assert conn.kinds() == ["config_option_update"]
    stored = instance._sessions[response.session_id]
    assert stored.cfg()["model"] == MODELS[1]
    assert session.load_settings()["model"] == MODELS[1]        # new sessions start there too


def test_a_model_that_offers_other_levels_keeps_the_nearest_one(agent, monkeypatch):
    instance, _, cwd = agent
    offered = {MODELS[0]: ["low", "high", "max"], MODELS[1]: ["none", "high"]}
    monkeypatch.setattr("freehand.session.model_efforts",
                        lambda config, model=None: offered[str(model if model is not None else config.get("model"))])

    async def scenario():
        response = await instance.new_session(cwd=str(cwd))
        await instance.set_config_option(options.EFFORT, response.session_id, "max")
        down = await instance.set_config_option(options.MODEL, response.session_id, MODELS[1])
        return response, down

    response, down = run(scenario())
    found = by_id(down.config_options)
    assert found[options.MODEL].current_value == MODELS[1]
    assert found[options.EFFORT].current_value == "high"         # "max" is gone, "high" is what is left
    assert [choice.name for choice in found[options.EFFORT].options] == ["Off", "High"]
    stored = instance._sessions[response.session_id]
    assert (stored.cfg()["model"], stored.cfg()["reasoning_effort"]) == (MODELS[1], "high")


def test_an_unknown_model_or_level_is_rejected(agent):
    instance, conn, cwd = agent
    from acp import RequestError

    async def scenario():
        response = await instance.new_session(cwd=str(cwd))
        with pytest.raises(RequestError) as model:
            await instance.set_config_option(options.MODEL, response.session_id, "no/such/model")
        with pytest.raises(RequestError) as level:
            await instance.set_config_option(options.EFFORT, response.session_id, "ultra")
        with pytest.raises(RequestError):
            await instance.set_config_option("something-else", response.session_id, "x")
        return model, level

    model, level = run(scenario())
    assert model.value.code == level.value.code == -32602
    assert conn.kinds() == []                                   # nothing changed, nothing announced


def test_initial_choices_are_honoured(agent):
    instance, _, cwd = agent

    async def scenario():
        return await instance.new_session(cwd=str(cwd), config_options=[
            {"configId": options.MODEL, "value": MODELS[1]},
            {"configId": options.EFFORT, "value": "xhigh"}])

    found = by_id(run(scenario()).config_options)
    assert found[options.MODEL].current_value == MODELS[1]
    assert found[options.EFFORT].current_value == "xhigh"


def test_a_missing_or_relative_folder_is_refused(agent):
    instance, _, cwd = agent
    from acp import RequestError

    async def scenario():
        with pytest.raises(RequestError) as missing:
            await instance.new_session(cwd=str(cwd / "nope"))
        with pytest.raises(RequestError) as relative:
            await instance.new_session(cwd="relative/folder")
        return missing, relative

    missing, relative = run(scenario())
    assert "does not exist" in missing.value.data["reason"]
    assert "absolute" in relative.value.data["reason"]


def test_a_turn_streams_text_and_tool_calls(agent, tmp_path):
    instance, conn, cwd = agent
    srv = FakeResponses([[call("bash", 1, command="echo hi > made.txt && cat made.txt")], [say("Made **made.txt**.")]])
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("provider", "openai-responses")

        async def scenario():
            response = await instance.new_session(cwd=str(cwd))
            return await instance.prompt(response.session_id, [TextContentBlock(text="make a file")])

        result = run(scenario())
    finally:
        srv.close()
    assert result.stop_reason == "end_turn"
    assert conn.text() == "Made **made.txt**."
    kinds = conn.kinds()
    assert kinds[0] == "tool_call" and "tool_call_update" in kinds
    started = next(u for u in conn.updates if u.session_update == "tool_call")
    assert started.title.startswith("echo hi") and started.kind == "execute"
    finished = next(u for u in conn.updates if u.session_update == "tool_call_update")
    assert finished.status == "completed" and finished.content[0].content.text == "hi"
    assert (cwd / "made.txt").read_text() == "hi\n"


def test_a_turn_can_be_stopped_and_the_session_goes_on(agent, monkeypatch):
    instance, conn, cwd = agent
    srv = FakeResponses([[say("first answer")], [say("second answer")]])
    seen: list[str] = []
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("provider", "openai-responses")

        def stop_while_it_works(stored):
            """Stop the turn while it runs, as an editor's Stop button does, once the reply has started."""
            original, wait = stored.controller.interrupt, 0.0
            while stored.status is None and not seen:
                wait += 0.02
                if wait > 20:
                    raise AssertionError("the turn never started")
                if any(u.session_update == "agent_message_chunk" for u in conn.updates) or wait > 0.5:
                    seen.append("interrupted")
                    original()
                    return
                time.sleep(0.02)

        async def scenario():
            response = await instance.new_session(cwd=str(cwd))
            stored = instance._sessions[response.session_id]
            threading.Thread(target=stop_while_it_works, args=(stored,), daemon=True).start()
            first = await instance.prompt(response.session_id, [TextContentBlock(text="go")])
            second = await instance.prompt(response.session_id, [TextContentBlock(text="again")])
            return first, second

        first, second = run(scenario())
    finally:
        srv.close()
    assert seen == ["interrupted"]
    assert first.stop_reason == second.stop_reason == "end_turn"
    assert conn.text() == "first answersecond answer"


def test_an_empty_message_is_refused(agent):
    instance, _, cwd = agent
    from acp import RequestError

    async def scenario():
        response = await instance.new_session(cwd=str(cwd))
        with pytest.raises(RequestError):
            await instance.prompt(response.session_id, [{"type": "audio", "data": "x", "mimeType": "audio/wav"}])

    run(scenario())


def test_a_prompt_reads_files_resources_and_images():
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    blocks = [{"type": "text", "text": "look at these"},
              {"type": "resource_link", "uri": "file:///tmp/project/a.py", "name": "a.py"},
              {"type": "resource", "resource": {"uri": "file:///tmp/project/b.md", "text": "notes"}},
              {"type": "image", "data": png, "mimeType": "image/png"},
              {"type": "image", "data": "not base64!", "mimeType": "image/png"}]
    assert options.text_in(blocks) == "look at these\n\n/tmp/project/a.py\n\n(file:///tmp/project/b.md)\nnotes"
    images = options.images_in(blocks)
    assert len(images) == 1 and images[0][1].startswith(b"\x89PNG")


def test_a_tool_title_is_the_line_a_person_reads():
    assert options.tool_title("bash", {"description": "Install deps", "command": "npm i"}) == "Install deps"
    assert options.tool_title("bash", {"command": "\n  ls -la\n  pwd"}) == "ls -la"
    assert options.tool_title("apply_patch", {"path": "a.py"}) == "apply_patch"
    assert options.tool_title("bash", None) == "bash"


def test_the_model_list_falls_back_to_the_one_in_use(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "offered_models", lambda cfg: (_ for _ in ()).throw(RuntimeError("no network")))
    assert options.models_for({"model": "only/one"}) == ["only/one"]
    assert options.models_for({}) == []


def test_the_command_is_listed_and_names_the_sdk_when_it_is_missing(monkeypatch, capsys):
    """`freehand acp` is a command of its own, and without the optional SDK it says how to install it."""
    from freehand import cli

    with pytest.raises(SystemExit) as exited:
        cli.main(["--help"])
    assert exited.value.code == 0
    assert "acp" in capsys.readouterr().out

    monkeypatch.setitem(sys.modules, "freehand.acp.agent", None)       # the SDK is not installed
    assert cli.main(["acp"]) == 2
    assert "freehand-ai[acp]" in capsys.readouterr().err


def test_a_choice_made_while_the_model_works_is_shown_at_once(agent, monkeypatch):
    """The picker says what was picked immediately; the turn in flight keeps the model it started with."""
    instance, conn, cwd = agent
    offered = {MODELS[0]: ["low", "high", "max"], MODELS[1]: ["low", "medium", "high", "xhigh", "max"]}
    monkeypatch.setattr("freehand.session.model_efforts",
                        lambda config, model=None: offered[str(model if model is not None else config.get("model"))])

    async def scenario():
        response = await instance.new_session(cwd=str(cwd))
        stored = instance._sessions[response.session_id]
        stored.controller.busy = True                        # a turn is running
        try:
            return response, await instance.set_config_option(options.MODEL, response.session_id, MODELS[1])
        finally:
            stored.controller.busy = False

    response, switched = run(scenario())
    found = by_id(switched.config_options)
    assert found[options.MODEL].current_value == MODELS[1]
    assert [choice.value for choice in found[options.EFFORT].options] == offered[MODELS[1]]
    stored = instance._sessions[response.session_id]
    assert stored.controller.pending == {options.MODEL: MODELS[1]}


def test_a_failed_turn_is_reported_with_its_reason(agent, monkeypatch):
    instance, conn, cwd = agent
    from acp import RequestError
    from freehand.control import ControlError

    async def scenario():
        response = await instance.new_session(cwd=str(cwd))
        stored = instance._sessions[response.session_id]
        monkeypatch.setattr(stored.controller, "send",
                            lambda text, images: (_ for _ in ()).throw(ControlError("No API key.")))
        with pytest.raises(RequestError) as failure:
            await instance.prompt(response.session_id, [TextContentBlock(text="hi")])
        return failure

    failure = run(scenario())
    assert "No API key." in failure.value.data["reason"]
