"""Versioned, secret-free workspace state persisted as a small per-user JSON file."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import platformdirs
from jsonschema import Draft202012Validator

from .connections import Config, ConnectionConfigError

STATE_VERSION = 1
PLOT_MODES = ("normalized", "subplots")

_NODE = {
    "type": "array",
    "prefixItems": [{"type": "string"}, {"type": "integer"}, {"type": "string"}],
    "minItems": 3,
    "maxItems": 3,
}
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["version"],
    "additionalProperties": False,
    "properties": {
        "version": {"const": STATE_VERSION},
        "profile": {"type": ["object", "null"]},
        "context_key": {"type": ["string", "null"]},
        "expanded": {"type": "array", "items": {"type": "array", "items": _NODE}},
        "branches": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "filter_text": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                },
            },
        },
        "selected": {"type": "array", "items": _NODE},
        "groups": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "channels": {"type": "array", "items": {"type": "string"}},
                    "axis": {"type": ["string", "null"]},
                    "start": {"type": "integer", "minimum": 0},
                    "count": {"type": ["integer", "null"], "minimum": 1},
                    "mode": {"enum": list(PLOT_MODES)},
                    "path": {"type": "array", "items": _NODE},
                },
            },
        },
    },
}


class WorkspaceError(RuntimeError):
    """Raised for unreadable, corrupt or unsupported workspace files."""


@dataclass(frozen=True, slots=True)
class SavedNode:
    entity: str
    iid: int
    name: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.entity, self.iid)


@dataclass
class BranchSettings:
    filter_text: str = ""
    offset: int = 0


@dataclass
class GroupSettings:
    channels: list[str] = field(default_factory=list)
    axis: str | None = None
    start: int = 0
    count: int | None = None
    mode: str = "normalized"
    path: list[SavedNode] = field(default_factory=list)


@dataclass
class WorkspaceState:
    profile: Config | None = None
    context_key: str | None = None
    expanded: list[tuple[SavedNode, ...]] = field(default_factory=list)
    branches: dict[str, BranchSettings] = field(default_factory=dict)
    selected: list[SavedNode] = field(default_factory=list)
    groups: dict[str, GroupSettings] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            # context variables may carry sensitive settings; they are re-imported from the profile file
            "profile": None if self.profile is None else self.profile.portable(include_context_variables=False),
            "context_key": self.context_key,
            "expanded": [[_node_json(n) for n in path] for path in self.expanded],
            "branches": {k: {"filter_text": v.filter_text, "offset": v.offset} for k, v in self.branches.items()},
            "selected": [_node_json(n) for n in self.selected],
            "groups": {
                k: {
                    "channels": list(g.channels),
                    "axis": g.axis,
                    "start": g.start,
                    "count": g.count,
                    "mode": g.mode,
                    "path": [_node_json(n) for n in g.path],
                }
                for k, g in self.groups.items()
            },
        }

    @classmethod
    def from_json(cls, data: object) -> WorkspaceState:
        errors = sorted(Draft202012Validator(_SCHEMA).iter_errors(data), key=lambda e: str(e.path))
        if errors:
            location = "/".join(str(p) for p in errors[0].absolute_path) or "workspace"
            raise WorkspaceError(f"Unsupported or corrupt workspace ({location}: {errors[0].validator})")
        assert isinstance(data, dict)
        profile = None
        if data.get("profile") is not None:
            try:
                profile = Config.parse(data["profile"], portable=True)
            except ConnectionConfigError as exc:
                raise WorkspaceError(f"Invalid saved connection profile: {exc}") from None
        return cls(
            profile=profile,
            context_key=data.get("context_key"),
            expanded=[tuple(_node(n) for n in path) for path in data.get("expanded", [])],
            branches={k: BranchSettings(**v) for k, v in data.get("branches", {}).items()},
            selected=[_node(n) for n in data.get("selected", [])],
            groups={
                k: GroupSettings(**{**v, "path": [_node(n) for n in v.get("path", [])]})
                for k, v in data.get("groups", {}).items()
            },
        )


def node_id(key: tuple[str, int] | None) -> str:
    """Stable string id of a node key; the root branch is ''."""
    return "" if key is None else f"{key[0]}:{key[1]}"


def default_path() -> Path:
    return Path(platformdirs.user_state_dir("odsblick", appauthor=False)) / "workspace.json"


class WorkspaceStore:
    """Reads and atomically writes one workspace file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_path()

    def load(self) -> WorkspaceState | None:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise WorkspaceError(f"Cannot read workspace {self.path}: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise WorkspaceError(f"Workspace {self.path} is not valid JSON: {exc}") from None
        return WorkspaceState.from_json(data)

    def save(self, state: WorkspaceState) -> None:
        payload = json.dumps(state.to_json(), indent=1)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".workspace-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def reset(self) -> None:
        self.path.unlink(missing_ok=True)


def _node_json(node: SavedNode) -> list[Any]:
    return [node.entity, node.iid, node.name]


def _node(value: list[Any]) -> SavedNode:
    return SavedNode(str(value[0]), int(value[1]), str(value[2]))
