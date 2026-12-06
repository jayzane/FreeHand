"""What an ACP client (T3 Code, Zed, …) shows as a session's model list and reasoning levels.

ACP has no model-list request: a client learns both from the `configOptions` a `session/new` answers with — a
`select` option with `category: "model"` is the model picker, one with `category: "thought_level"` is the reasoning
level picker. FreeHand already discovers both for its own pickers (`ui.offered_models`, `session.model_efforts`), so
this only reshapes that into the protocol's vocabulary. Nothing here talks to a model service.
"""
from __future__ import annotations

import base64
import binascii
from typing import Any

from freehand import session, ui

MODEL = "model"
EFFORT = "reasoning_effort"
EFFORT_NAMES = {"none": "Off", "low": "Low", "medium": "Medium", "high": "High", "xhigh": "Extra high", "max": "Max"}


def model_label(cfg: dict[str, Any], model: str) -> str:
    """What a picker calls *model*: the name its service publishes, else the ID the person types."""
    known = session.models_cache().get("models")
    entry = known.get(model) if isinstance(known, dict) else None
    name = entry.get("display_name") if isinstance(entry, dict) else None
    return name.strip() if isinstance(name, str) and name.strip() else model


def models_for(cfg: dict[str, Any]) -> list[str]:
    """The models this session can switch to: the connection's saved list, else discovery, else the one it has.
    Never raises: a picker with one model is better than a session that cannot start."""
    try:
        found = [m for m in ui.offered_models(cfg) if isinstance(m, str) and m]
    except Exception:  # noqa: BLE001 - no key, no network, a service without a list: the current model still works
        found = []
    current = cfg.get("model")
    if isinstance(current, str) and current and current not in found:
        found.insert(0, current)
    return found


def efforts_for(cfg: dict[str, Any], model: str) -> list[str]:
    """The levels *model* takes at this service; [] when its reasoning cannot be set."""
    try:
        return [e for e in session.model_efforts(cfg, model) if isinstance(e, str) and e]
    except Exception:  # noqa: BLE001
        return []


def model_option(cfg: dict[str, Any], models: list[str], current: str | None = None) -> dict[str, Any] | None:
    """The `model` config option, or None when there is nothing to choose between."""
    chosen = current or str(cfg.get("model") or "")
    if not models or not chosen:
        return None
    return {"id": MODEL, "name": "Model", "category": "model", "type": "select", "currentValue": chosen,
            "options": [{"value": model, "name": model_label(cfg, model)} for model in models]}


def effort_option(cfg: dict[str, Any], model: str, current: str | None = None) -> dict[str, Any] | None:
    """The `reasoning_effort` config option, or None when the model's levels cannot be set."""
    offered = efforts_for(cfg, model)
    if not offered:
        return None
    chosen = current if current in offered else session.fit_effort(cfg.get("reasoning_effort"), offered)
    return {"id": EFFORT, "name": "Reasoning effort", "category": "thought_level", "type": "select",
            "currentValue": chosen,
            "options": [{"value": level, "name": EFFORT_NAMES.get(level, ui.effort_label(level, offered))}
                        for level in offered]}


def config_options(cfg: dict[str, Any], models: list[str] | None = None,
                   current: str | None = None, effort: str | None = None) -> list[dict[str, Any]]:
    """Every option this session advertises, in the order a picker shows them."""
    models = models_for(cfg) if models is None else models
    chosen = current or str(cfg.get("model") or "")
    found = [model_option(cfg, models, chosen), effort_option(cfg, chosen, effort)]
    return [option for option in found if option is not None]


def images_in(blocks: list[Any]) -> list[tuple[str, bytes]]:
    """The images of a prompt, decoded and named, as the Controller stores them."""
    images: list[tuple[str, bytes]] = []
    for block in blocks or []:
        kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if kind != "image":
            continue
        data = block.get("data") if isinstance(block, dict) else block.data
        try:
            images.append((f"image-{len(images) + 1}.png", base64.b64decode(str(data or ""), validate=True)))
        except (binascii.Error, ValueError):
            continue
    return images


def text_in(blocks: list[Any]) -> str:
    """The prompt as the model reads it: its words, and where each attached file or resource is.

    ACP sends a mention of a file as a `resource_link` and an attached resource as `resource`. FreeHand reads files
    with its own tools, so the path is what it needs; a linked resource's own text is appended as it was sent."""
    parts: list[str] = []
    for block in blocks or []:
        kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        value = (lambda key: block.get(key)) if isinstance(block, dict) else (lambda key: getattr(block, key, None))
        if kind == "text":
            text = value("text")
            if isinstance(text, str) and text:
                parts.append(text)
        elif kind == "resource_link":
            uri = str(value("uri") or "")
            if uri:
                parts.append(uri[7:] if uri.startswith("file://") else uri)
        elif kind == "resource":
            resource = value("resource") or {}
            text = resource.get("text") if isinstance(resource, dict) else None
            uri = resource.get("uri") if isinstance(resource, dict) else None
            if isinstance(text, str) and text:
                parts.append(f'{f"({uri})" if uri else ""}\n{text}'.strip())
            elif uri:
                parts.append(str(uri))
    return "\n\n".join(parts)


def tool_title(name: str, args: Any) -> str:
    """One line for a tool call in the client's log: what the command or tool is doing."""
    if not isinstance(args, dict):
        return name
    description = args.get("description")
    if isinstance(description, str) and description.strip():
        return " ".join(description.split())[:120]
    command = args.get("command")
    if isinstance(command, str):
        first = next((line.strip() for line in command.splitlines() if line.strip()), "")
        if first:
            return first[:160]
    return name


__all__ = ["EFFORT", "MODEL", "config_options", "efforts_for", "effort_option", "images_in", "model_label",
           "model_option", "models_for", "text_in", "tool_title"]
