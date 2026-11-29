from __future__ import annotations

import json
from pathlib import Path

import pytest

from odsblick.connections import Config
from odsblick.workspace import (
    BranchSettings,
    GroupSettings,
    SavedNode,
    WorkspaceError,
    WorkspaceState,
    WorkspaceStore,
)


def _state() -> WorkspaceState:
    profile = Config("srv", "https://h/api", "basic", username="u", context_variables={"TOKENISH": "x"})
    project = SavedNode("Project", 1, "Project A")
    return WorkspaceState(
        profile=profile,
        context_key=profile.context_key,
        expanded=[(project,), (project, SavedNode("TestStep", 10, "Step 0"))],
        branches={"Project:1": BranchSettings("step", 200)},
        selected=[SavedNode("SubMatrix", 200, "Profile_1")],
        groups={"SubMatrix:200": GroupSettings(["U_q"], "Time", 5, 100, "subplots", [project])},
    )


def test_round_trip_is_secret_free_and_atomic(tmp_path: Path) -> None:
    store = WorkspaceStore(tmp_path / "nested" / "workspace.json")
    store.save(_state())
    loaded = store.load()
    assert loaded is not None
    assert loaded.expanded == _state().expanded and loaded.groups == _state().groups
    assert loaded.branches == {"Project:1": BranchSettings("step", 200)}
    assert loaded.profile is not None and loaded.profile.context_variables == {}
    text = store.path.read_text(encoding="utf-8")
    assert "TOKENISH" not in text and "password" not in text
    assert [p.name for p in store.path.parent.iterdir()] == ["workspace.json"]  # no temp leftovers


def test_missing_file_is_empty_and_reset_removes_only_own_file(tmp_path: Path) -> None:
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    store = WorkspaceStore(tmp_path / "workspace.json")
    assert store.load() is None
    store.save(WorkspaceState())
    store.reset()
    assert not store.path.exists() and other.exists()


def test_workspace_without_group_paths_remains_readable() -> None:
    state = _state().to_json()
    del state["groups"]["SubMatrix:200"]["path"]
    assert WorkspaceState.from_json(state).groups["SubMatrix:200"].path == []


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"version": 99}),
        json.dumps({"version": 1, "selected": [["SubMatrix", "x", "n"]]}),
        json.dumps(
            {"version": 1, "profile": {"name": "a", "url": "u", "auth_type": "basic", "username": "u", "password": "p"}}
        ),
    ],
)
def test_corrupt_or_unsupported_files_raise(tmp_path: Path, content: str) -> None:
    path = tmp_path / "workspace.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(WorkspaceError):
        WorkspaceStore(path).load()
    assert path.read_text(encoding="utf-8") == content
