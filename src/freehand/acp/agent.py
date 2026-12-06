"""FreeHand as an Agent Client Protocol (ACP) agent, over stdio: `freehand acp`.

The protocol has no request for "say what you are doing": a turn is a `session/prompt` that answers when the reply
is done, and everything the model does meanwhile arrives as `session/update` notifications. FreeHand already has the
loop an interface needs — `control.Controller`, the same one the browser and desktop drive: it runs the turn in a
thread, takes the files' snapshot, follows the running command's output and can be interrupted. This module is the
adapter: ACP's session is a FreeHand session on disk, its notifications are the Controller's events, and its model
and reasoning pickers are the two `configOptions` FreeHand already knows how to discover.

Only JSON-RPC is written to stdout; every log line goes to stderr.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from freehand import __version__, session
from freehand.acp import options
from freehand.control import ControlError, Controller

LOG = logging.getLogger("freehand.acp")


def _acp() -> Any:
    """The SDK, imported when a session starts: `freehand` itself must import without ACP installed."""
    try:
        import acp  # noqa: PLC0415
        import acp.schema as schema  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - the error is what the person sees
        raise SystemExit(f"`freehand acp` needs the ACP SDK: pip install 'freehand-ai[acp]' ({exc})") from None
    return acp, schema


class Session:
    """One ACP session: a FreeHand session on disk, its Controller, and the turn under way."""

    def __init__(self, session_id: str, controller: Controller) -> None:
        self.id = session_id
        self.controller = controller
        self.models: list[str] = []
        self.model: str = ""
        self.loop: asyncio.AbstractEventLoop | None = None
        self.done: asyncio.Event | None = None
        self.listener: Any = None
        self.status: str | None = None
        self.summary = ""
        self.cancelled = False
        self.open_tools: list[tuple[str, str]] = []      # (tool name, ACP id), in the order they started
        self.counter = 0

    def cfg(self) -> dict[str, Any]:
        return self.controller.agent.cfg

    def efforts(self, model: str) -> list[str]:
        return options.efforts_for(self.cfg(), model)

    def effort(self) -> str | None:
        value = self.choice(options.EFFORT) or self.cfg().get("reasoning_effort")
        return value if isinstance(value, str) else None

    def choice(self, key: str) -> Any:
        """What a picker shows: a choice made while the model works takes effect at the end of the turn, and until
        then the picker already says it was taken."""
        pending = self.controller.pending.get(key)
        return pending if isinstance(pending, str) else None

    def options(self) -> list[dict[str, Any]]:
        return options.config_options(self.cfg(), self.models, self.model, self.effort())

    def start_tool(self, name: str) -> str:
        """An ACP id for this tool call: tools can run more than once in a turn, so each start gets its own."""
        self.counter += 1
        tool_id = f"tool-{self.counter}"
        self.open_tools.append((name, tool_id))
        return tool_id

    def end_tool(self, name: str) -> str:
        for index, (started, tool_id) in enumerate(self.open_tools):
            if started == name:
                del self.open_tools[index]
                return tool_id
        return self.start_tool(name)


class FreehandAcpAgent:
    """The ACP `Agent` the SDK dispatches to. One per process, one Session per `session/new`."""

    def __init__(self) -> None:
        self._conn: Any = None
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    # ---- lifecycle ------------------------------------------------------------------------------------------------ #
    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, client_capabilities: Any = None,
                         client_info: Any = None, **kwargs: Any) -> Any:
        acp, schema = _acp()
        return schema.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_capabilities=schema.AgentCapabilities(
                load_session=False,
                prompt_capabilities=schema.PromptCapabilities(image=True, audio=False, embedded_context=True),
            ),
            agent_info=schema.Implementation(name="freehand", title="FreeHand", version=__version__),
        )

    async def authenticate(self, method_id: str, **kwargs: Any) -> None:
        return None

    # ---- sessions ------------------------------------------------------------------------------------------------- #
    async def new_session(self, cwd: str, additional_directories: list[str] | None = None,
                          mcp_servers: list[Any] | None = None, config_options: list[Any] | None = None,
                          **kwargs: Any) -> Any:
        _, schema = _acp()
        folder = Path(cwd).expanduser()
        if not folder.is_absolute():
            raise _invalid({"cwd": cwd, "reason": "the working directory must be an absolute path"})
        if not folder.is_dir():
            raise _invalid({"cwd": cwd, "reason": "the working directory does not exist or is not a folder"})
        acp_session = await asyncio.to_thread(self._create, folder.resolve(), asyncio.get_running_loop())
        for choice in config_options or []:
            config_id = _field(choice, "configId", "config_id")
            value = _field(choice, "value")
            if isinstance(config_id, str) and isinstance(value, str):
                await self._apply(acp_session, config_id, value)
        LOG.info("session %s in %s (model %s)", acp_session.id, folder, acp_session.model)
        return schema.NewSessionResponse(
            session_id=acp_session.id, config_options=_options_of(acp_session)
        )

    def _create(self, cwd: Path, loop: asyncio.AbstractEventLoop) -> Session:
        """A FreeHand session and its Controller (whose start reads the settings and the transcript: a disk call)."""
        controller = Controller(session.create(cwd, interactive=True), cwd)
        acp_session = Session(uuid.uuid4().hex, controller)
        acp_session.loop = loop
        acp_session.model = str(controller.agent.cfg.get("model") or "")
        acp_session.models = options.models_for(controller.agent.cfg)
        with self._lock:
            self._sessions[acp_session.id] = acp_session
        return acp_session

    async def set_config_option(self, config_id: str, session_id: str, value: str | bool,
                                **kwargs: Any) -> Any:
        _, schema = _acp()
        acp_session = self._session(session_id)
        if not isinstance(value, str):
            raise _invalid({"configId": config_id, "reason": "only select options can be set"})
        await self._apply(acp_session, config_id, value)
        found = _options_of(acp_session)
        await self._notify(acp_session, schema.ConfigOptionUpdate(config_options=_typed(found)))
        return schema.SetSessionConfigOptionResponse(config_options=_typed(found))

    async def _apply(self, acp_session: Session, config_id: str, value: str) -> None:
        """Take one picker's choice: remembered for the session, and for the runs after it. Mid-turn, the Controller
        holds it until the turn ends, as the terminal and the browser do."""
        if config_id == options.MODEL:
            if value not in acp_session.models:
                raise _invalid({"configId": config_id, "value": value, "reason": "not a model of this session"})
            await asyncio.to_thread(self._configure, acp_session, options.MODEL, value)
            acp_session.model = value
            return
        if config_id == options.EFFORT:
            offered = acp_session.efforts(acp_session.model)
            if value not in offered:
                raise _invalid({"configId": config_id, "value": value, "reason": "not a level of this model"})
            await asyncio.to_thread(self._configure, acp_session, options.EFFORT, value)
            return
        raise _invalid({"configId": config_id, "reason": "unknown option"})

    @staticmethod
    def _configure(acp_session: Session, key: str, value: str) -> None:
        try:
            acp_session.controller.configure(key, value)
        except ControlError as exc:
            raise _invalid({"reason": str(exc)}) from None
        cfg = acp_session.cfg()
        if key == options.MODEL:                     # a new model can take other levels: keep the nearest one
            fitted = session.fit_effort(cfg.get("reasoning_effort"), options.efforts_for(cfg, value))
            if fitted != cfg.get("reasoning_effort"):
                acp_session.controller.configure(options.EFFORT, fitted)

    # ---- a turn --------------------------------------------------------------------------------------------------- #
    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> Any:
        _, schema = _acp()
        acp_session = self._session(session_id)
        text = options.text_in(prompt)
        images = options.images_in(prompt)
        if not text.strip() and not images:
            raise _invalid({"reason": "the message is empty"})
        self._assert_idle(acp_session)
        acp_session.status, acp_session.summary, acp_session.cancelled = None, "", False
        acp_session.done = asyncio.Event()
        acp_session.listener = _Listener(acp_session, lambda event: self._publish(acp_session, event))
        acp_session.controller.listeners.append(acp_session.listener)
        try:
            try:
                started = acp_session.controller.send(text, images)
            except ControlError as exc:
                raise _internal(str(exc)) from None
            if started == "queued":                  # nothing else can be running: `_assert_idle` said so
                raise _internal("the turn could not start")
            await acp_session.done.wait()
        finally:
            if acp_session.listener in acp_session.controller.listeners:
                acp_session.controller.listeners.remove(acp_session.listener)
            acp_session.listener = None
        if acp_session.status == "error":
            raise _internal(acp_session.summary or "the turn failed")   # the client shows why, not an empty reply
        return schema.PromptResponse(stop_reason="cancelled" if acp_session.cancelled else "end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        acp_session = self._sessions.get(session_id)
        if acp_session is not None:
            acp_session.cancelled = True
            acp_session.controller.interrupt()

    def _assert_idle(self, acp_session: Session) -> None:
        if acp_session.controller.busy or (acp_session.done is not None and not acp_session.done.is_set()):
            raise _invalid({"reason": "the session is still working on the previous message"})

    async def _publish(self, acp_session: Session, event: dict[str, Any]) -> None:
        """One Controller event, as the ACP notifications a client draws its conversation from."""
        _, schema = _acp()
        kind = event.get("type")
        if kind == "text":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                await self._notify(acp_session, _chunk(schema, "AgentMessageChunk", delta))
        elif kind == "reasoning":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                await self._notify(acp_session, _chunk(schema, "AgentThoughtChunk", delta))
        elif kind == "tool_start":
            name = str(event.get("name") or "tool")
            tool_id = acp_session.start_tool(name)
            await self._notify(acp_session, schema.ToolCallStart(
                tool_call_id=tool_id, title=options.tool_title(name, event.get("args")), name=name,
                kind="execute" if name == "bash" else "other", status="in_progress",
                raw_input=event.get("args") if isinstance(event.get("args"), dict) else None))
        elif kind == "tool_end":
            tool_id = acp_session.end_tool(str(event.get("name") or "tool"))
            output = event.get("output")
            await self._notify(acp_session, schema.ToolCallProgress(
                tool_call_id=tool_id, status="completed" if event.get("ok", True) else "failed",
                content=[{"type": "content", "content": {"type": "text", "text": str(output or "")}}]
                if output else None))
        elif kind == "turn_end":
            acp_session.status = str(event.get("status") or "")
            acp_session.summary = str(event.get("summary") or "")
            if acp_session.status == "interrupted":
                acp_session.cancelled = True
        elif kind == "idle":
            # The turn is over only once the Controller has let the session go: `idle` follows `turn_end`, and
            # a client that sends its next message the moment a prompt answers must not find it still busy.
            done = acp_session.done
            if done is not None and not done.is_set():
                done.set()

    async def _notify(self, acp_session: Session, update: Any) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            await conn.session_update(session_id=acp_session.id, update=update)
        except Exception:  # noqa: BLE001 - a client that went away must not stop the turn
            LOG.debug("could not send an update to the client", exc_info=True)

    def _session(self, session_id: str) -> Session:
        acp_session = self._sessions.get(session_id)
        if acp_session is None:
            raise _invalid({"sessionId": session_id, "reason": "unknown session"})
        return acp_session


class _Listener:
    """The Controller's event listener: hands each event to the event loop the ACP turn is waiting on."""

    def __init__(self, acp_session: Session, publish: Callable[[dict[str, Any]], Any]) -> None:
        self.session = acp_session
        self.publish = publish

    def __call__(self, event: dict[str, Any]) -> None:
        loop = self.session.loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self.publish(event)))


def _chunk(schema: Any, name: str, text: str) -> Any:
    return getattr(schema, name)(content={"type": "text", "text": text})


def _options_of(acp_session: Session) -> list[Any]:
    return _typed(acp_session.options())


def _typed(entries: list[Any]) -> list[Any]:
    """The option entries as the SDK's models: `Session.options()` answers dicts, which a response type-checks."""
    from pydantic import BaseModel  # noqa: PLC0415

    _, schema = _acp()
    return [entry if isinstance(entry, BaseModel) else schema.SessionConfigOptionSelect.model_validate(entry)
            for entry in entries]


def _field(value: Any, *names: str) -> Any:
    for name in names:
        if isinstance(value, dict) and name in value:
            return value[name]
        if getattr(value, name, None) is not None:
            return getattr(value, name)
        snake = "".join("_" + c.lower() if c.isupper() else c for c in name)
        if getattr(value, snake, None) is not None:
            return getattr(value, snake)
    return None


def _invalid(data: dict[str, Any]) -> Exception:
    from acp import RequestError  # noqa: PLC0415
    return RequestError.invalid_params(data)


def _internal(reason: str) -> Exception:
    from acp import RequestError  # noqa: PLC0415
    return RequestError.internal_error({"reason": reason})


def serve() -> None:
    """Answer ACP on stdin/stdout until the client closes the pipe."""
    acp, _ = _acp()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="freehand-acp: %(message)s")
    asyncio.run(acp.run_agent(FreehandAcpAgent()))


__all__ = ["FreehandAcpAgent", "Session", "serve"]
