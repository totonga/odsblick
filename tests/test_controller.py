from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import Channel, FakeOds, build_tree

from odsblick.connections import Config
from odsblick.controller import ImmediateRunner, Outcome, WorkbenchController, _run
from odsblick.hierarchy import NodeRef
from odsblick.workspace import WorkspaceStore

PROFILE = Config("demo", "https://h/api", "basic", username="u")


class QueueRunner(ImmediateRunner):
    """Defers jobs until ``run_all``/``run_next`` so tests can interleave UI commands."""

    def __init__(self) -> None:
        self.jobs: list[tuple[Callable[[], Any], Callable[[Outcome], None]]] = []

    def submit(self, job: Callable[[], Any], done: Callable[[Outcome], None]) -> None:
        self.jobs.append((job, done))

    def run_next(self) -> None:
        job, done = self.jobs.pop(0)
        done(_run(job))

    def run_all(self) -> None:
        while self.jobs:
            self.run_next()


def _controller(fake: FakeOds, tmp_path: Path, **kwargs: Any) -> WorkbenchController:
    controller = WorkbenchController(
        connector=lambda config, secret: fake, workspace=WorkspaceStore(tmp_path / "ws.json"), **kwargs
    )
    controller.set_profile(PROFILE)
    return controller


def _path_to_submatrix(controller: WorkbenchController) -> tuple[NodeRef, ...]:
    path: tuple[NodeRef, ...] = ()
    for name in ("Project A", "Step 0", "Measurement"):
        row = next(r for r in controller.tree_rows() if r.kind == "node" and r.text == name)
        path = row.path
        controller.expand(path)
    row = next(r for r in controller.tree_rows() if r.text == "Profile_1")
    return row.path


def test_connect_browse_select_load_unload(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    topics: list[str] = []
    controller.subscribe(topics.append)
    controller.connect()
    assert controller.connected and [r.text for r in controller.tree_rows()] == ["Project A", "Project B"]

    path = _path_to_submatrix(controller)
    controller.select(path[-1])
    group = controller.groups["SubMatrix:200"]
    assert group.info is not None and group.axis == "Time"
    assert next(r for r in controller.tree_rows() if r.text == "Profile_1").selected

    controller.update_group(group.id, channels=("U_q", "Torque"), start=10, count=100)
    assert group.estimate is not None and not group.estimate.problems
    controller.load_group(group.id)
    assert group.dataset is not None and group.dataset.frame.shape == (100, 2)
    assert "channels" in group.dataset.stats and controller.store.pinned_bytes == group.dataset.nbytes

    bulk_before = len(fake_ods.bulk_calls)
    controller.load_group(group.id)  # identical request: resident data reused
    assert len(fake_ods.bulk_calls) == bulk_before
    controller.unload_group(group.id)
    assert group.dataset is None and controller.store.resident_bytes > 0 and controller.store.pinned_bytes == 0
    controller.load_group(group.id)
    assert len(fake_ods.bulk_calls) == bulk_before
    assert "group:SubMatrix:200" in topics


def test_over_budget_request_is_blocked_before_reading(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path, budget_bytes=30_000)
    controller.connect()
    controller.select(_path_to_submatrix(controller)[-1])
    group = controller.groups["SubMatrix:200"]
    controller.update_group(group.id, channels=("U_q", "Torque"))
    controller.load_group(group.id)
    assert fake_ods.bulk_calls == [] and group.dataset is None
    assert group.error is not None and "Select fewer channels" in group.error
    controller.update_group(group.id, count=50)
    controller.load_group(group.id)
    assert group.dataset is not None


def test_missing_axis_requires_explicit_choice(fake_ods: FakeOds, tmp_path: Path) -> None:
    fake_ods.channels[200][0].independent = False
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.select(_path_to_submatrix(controller)[-1])
    group = controller.groups["SubMatrix:200"]
    controller.update_group(group.id, channels=("U_q",), count=10)
    controller.load_group(group.id)
    assert group.dataset is None and "Choose an axis" in (group.error or "")
    controller.update_group(group.id, axis="")
    controller.load_group(group.id)
    assert group.dataset is not None and group.dataset.axis_label == "Sample index"


def test_stale_results_are_discarded(fake_ods: FakeOds, tmp_path: Path) -> None:
    runner = QueueRunner()
    controller = _controller(fake_ods, tmp_path, runner=runner)
    controller.connect()
    controller.disconnect()  # before the connection job finished
    runner.run_all()
    assert controller.status == "disconnected" and fake_ods.closed

    other = build_tree(FakeOds())
    controller = WorkbenchController(runner=runner, connector=lambda c, s: other)
    controller.set_profile(PROFILE)
    controller.connect()
    runner.run_all()
    project = controller.tree_rows()[0].path
    controller.expand(project)
    controller.set_filter("Project:1", "Step 2")
    runner.run_next()  # first (unfiltered) result arrives late and must be ignored
    assert controller.branches["Project:1"].window is None
    runner.run_all()
    window = controller.branches["Project:1"].window
    assert window is not None
    assert [n.name for n in window.items] == ["Step 2"]


def test_cancel_and_deselect_during_load(fake_ods: FakeOds, tmp_path: Path) -> None:
    runner = QueueRunner()
    controller = _controller(fake_ods, tmp_path, runner=runner)
    controller.connect()
    runner.run_all()
    controller.select(NodeRef("SubMatrix", "AoSubmatrix", 200, "Profile_1"))
    runner.run_all()
    group = controller.groups["SubMatrix:200"]
    controller.update_group(group.id, channels=("U_q", "Torque"), count=10)
    controller.load_group(group.id)
    controller.cancel_load(group.id)
    runner.run_all()
    assert group.dataset is None and group.busy is None and len(fake_ods.bulk_calls) == 0
    assert controller.notices[-1].text.endswith("cancelled.")

    controller.load_group(group.id)
    controller.deselect(group.id)
    runner.run_all()
    assert controller.store.resident_bytes == 0 and "SubMatrix:200" not in controller.groups


def _column_path(controller: WorkbenchController, name: str = "U_q") -> tuple[NodeRef, ...]:
    path = _path_to_submatrix(controller)
    controller.expand(path)
    return next(row.path for row in controller.tree_rows() if row.text == name)


@pytest.mark.parametrize("rows", [0, 1, 100_000, 100_001])
@pytest.mark.parametrize("ignore_window", [False, True])
def test_preview_boundaries(rows: int, ignore_window: bool) -> None:
    fake = build_tree(FakeOds(ignore_window_for_external=ignore_window), rows=rows)
    controller = WorkbenchController(connector=lambda c, s: fake)
    controller.set_profile(PROFILE)
    controller.connect()
    controller.focus_preview(_column_path(controller))
    assert fake.bulk_calls == [] and not controller.preview.enabled
    controller.request_preview()
    preview = controller.preview
    assert preview.error is None
    if rows == 0:
        assert preview.dataset is None and "no values" in preview.message and not fake.bulk_calls
    else:
        dataset = preview.dataset
        assert dataset is not None
        assert dataset.frame.shape == (min(rows, 100_000), 1)
        assert (dataset.frame.index[0], dataset.frame.index[-1]) == (0, min(rows, 100_000) - 1)
        assert fake.bulk_calls == [{"submatrix": 200, "patterns": ["U_q"], "start": 0, "limit": min(rows, 100_000)}]
        assert bool(dataset.notices) == (ignore_window and rows > 100_000)
        controller.request_preview()
        assert len(fake.bulk_calls) == 1
        controller.close_preview()
        assert controller.store.pinned_bytes == 0 and controller.store.resident_bytes > 0
    controller.close()
    assert controller.store.resident_bytes == 0


@pytest.mark.parametrize("datatype", ["DT_DATE", "DT_STRING", "DT_COMPLEX", ""])
def test_preview_rejects_non_numeric_metadata(datatype: str, fake_ods: FakeOds, tmp_path: Path) -> None:
    fake_ods.channels[200][1].datatype = datatype
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.focus_preview(_column_path(controller))
    controller.request_preview()
    assert "known numeric type" in (controller.preview.error or "")
    assert fake_ods.bulk_calls == [] and len(controller.store) == 0


def test_preview_reuses_normal_plot_and_its_axis(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    path = _column_path(controller)
    controller.select(path[-2])
    controller.update_group("SubMatrix:200", channels=("U_q",))
    controller.load_group("SubMatrix:200")
    assert len(fake_ods.bulk_calls) == 2
    controller.focus_preview(path)
    controller.set_preview_enabled(True)
    assert controller.preview.dataset is not None and len(fake_ods.bulk_calls) == 2
    time_path = next(row.path for row in controller.tree_rows() if row.text == "Time")
    controller.focus_preview(time_path)
    assert controller.preview.dataset is not None and len(fake_ods.bulk_calls) == 2
    np.testing.assert_array_equal(controller.preview.dataset.frame["Time"], np.arange(1000) * 0.5)
    controller.focus_preview(path[:-1])
    assert controller.preview.dataset is None and not controller.preview.visible


def test_preview_boolean_and_missing_instance(fake_ods: FakeOds, tmp_path: Path) -> None:
    fake_ods.channels[200][1].datatype = "DT_BOOLEAN"
    fake_ods.channels[200][1].values = np.ones(1000, dtype=bool)
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    path = _column_path(controller)
    controller.focus_preview(path)
    controller.request_preview()
    assert controller.preview.dataset is not None
    assert controller.preview.dataset.frame["U_q"].all()
    controller.close_preview()
    fake_ods.instances["LocalColumn"] = [node for node in fake_ods.instances["LocalColumn"] if node.iid != path[-1].iid]
    controller.request_preview()
    assert "no longer exists" in (controller.preview.error or "") and len(fake_ods.bulk_calls) == 1


def test_preview_rejects_ambiguous_names(fake_ods: FakeOds, tmp_path: Path) -> None:
    fake_ods.add_submatrix(202, "Ambiguous", 100, [Channel("a*", np.ones(10)), Channel("ab", np.ones(10))])
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.focus_preview(
        (NodeRef("SubMatrix", "AoSubmatrix", 202, "Ambiguous"), NodeRef("LocalColumn", "AoLocalColumn", 202000, "a*"))
    )
    controller.request_preview()
    assert "would also match" in (controller.preview.error or "") and not fake_ods.bulk_calls


def test_preview_coalesces_queued_selections_and_disable(fake_ods: FakeOds, tmp_path: Path) -> None:
    runner = QueueRunner()
    controller = _controller(fake_ods, tmp_path)
    controller.runner = runner
    controller.connect()
    runner.run_all()
    path = (
        NodeRef("SubMatrix", "AoSubmatrix", 200, "Profile_1"),
        NodeRef("LocalColumn", "AoLocalColumn", 200001, "U_q"),
    )
    other = (*path[:-1], NodeRef("LocalColumn", "AoLocalColumn", 200002, "Torque"))
    controller.focus_preview(path)
    controller.set_preview_enabled(True)
    controller.request_preview()
    assert len(runner.jobs) == 1
    controller.focus_preview(other)
    runner.run_all()
    assert [call["patterns"] for call in fake_ods.bulk_calls] == [["Torque"]]
    assert controller.preview.dataset is not None and controller.preview.dataset.request.channels == ("Torque",)
    controller.focus_preview(path)
    controller.set_preview_enabled(False)
    runner.run_all()
    assert len(fake_ods.bulk_calls) == 1 and controller.preview.dataset is None


def test_refresh_preserves_snapshots_but_forces_fresh_data(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    path = _column_path(controller)
    controller.select(path[-2])
    gid = "SubMatrix:200"
    controller.update_group(gid, channels=("U_q",), axis="")
    controller.load_group(gid)
    old = controller.groups[gid].dataset
    assert old is not None
    controller.focus_preview(path)
    controller.request_preview()
    assert controller.preview.dataset is old and old.pins == 2
    before = len(fake_ods.bulk_calls)
    controller.refresh("")
    assert controller.groups[gid].dataset is old and controller.preview.dataset is old
    assert not old.reusable and len(fake_ods.bulk_calls) == before
    fake_ods.channels[200][1].values = np.full(1000, 42.0)
    controller.load_group(gid)
    fresh = controller.groups[gid].dataset
    assert fresh is not None and fresh is not old and fresh.frame["U_q"].eq(42).all()
    assert len(fake_ods.bulk_calls) == before + 1
    controller.request_preview()
    assert controller.preview.dataset is fresh and old.pins == 0
    assert controller.store.resident_bytes == fresh.nbytes


def test_refresh_and_disconnect_cancel_pending_preview(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.focus_preview(_column_path(controller))
    runner = QueueRunner()
    controller.runner = runner
    controller.request_preview()
    controller.refresh("")
    runner.run_all()
    assert not fake_ods.bulk_calls and not controller.preview.busy
    controller.request_preview()
    controller.disconnect()
    runner.run_all()
    assert not fake_ods.bulk_calls and controller.preview.dataset is None and len(controller.store) == 0


def test_worker_pins_result_before_next_load_admission(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path, budget_bytes=28_000)
    controller.connect()
    for iid in (200, 201):
        controller.select(NodeRef("SubMatrix", "AoSubmatrix", iid, "Profile"))
        controller.update_group(f"SubMatrix:{iid}", channels=("U_q",), axis="", count=500)
    runner = QueueRunner()
    controller.runner = runner
    controller.load_group("SubMatrix:200")
    controller.load_group("SubMatrix:201")
    job, done = runner.jobs.pop(0)
    first = _run(job)
    assert first.error is None and controller.store.pinned_bytes > 0
    runner.run_next()
    assert "Select fewer channels" in (controller.groups["SubMatrix:201"].error or "")
    done(first)
    assert controller.groups["SubMatrix:200"].dataset is not None
    assert [c["submatrix"] for c in fake_ods.bulk_calls] == [200]


def test_workspace_restores_after_reopen_without_auto_connect_or_load(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    path = _path_to_submatrix(controller)
    controller.set_filter("Project:1", "Step")
    controller.select(path[-1])
    controller.update_group("SubMatrix:200", channels=("U_q",), start=5, count=20, mode="subplots")
    controller.load_group("SubMatrix:200")
    controller.close()
    assert fake_ods.closed

    fresh = build_tree(FakeOds())
    fresh.instances["TestStep"] = [i for i in fresh.instances["TestStep"] if i.name != "Step 0"]
    fresh.add("TestStep", 10, "Step 0 renamed", 1)
    reopened = WorkbenchController(connector=lambda c, s: fresh, workspace=WorkspaceStore(tmp_path / "ws.json"))
    assert reopened.profile is not None and reopened.profile.portable() == PROFILE.portable()
    assert reopened.status == "disconnected"
    reopened.connect()
    assert set(reopened.branches) == {"", "Project:1", "TestStep:10", "MeaResult:100"}
    assert reopened.branches["Project:1"].filter_text == "Step"
    group = reopened.groups["SubMatrix:200"]
    assert (group.channels, group.start, group.count, group.mode) == (("U_q",), 5, 20, "subplots")
    assert [node.name for node in group.path] == ["Project A", "Step 0 renamed", "Measurement", "Profile_1"]
    assert group.dataset is None and fresh.bulk_calls == []

    reopened.collapse(reopened.branches["TestStep:10"].path)
    assert set(reopened.branches) == {"", "Project:1"}
    reopened.close()
    third = WorkbenchController(
        connector=lambda c, s: build_tree(FakeOds()), workspace=WorkspaceStore(tmp_path / "ws.json")
    )
    third.connect()
    assert set(third.branches) == {"", "Project:1"}
    assert [node.name for node in third.groups["SubMatrix:200"].path] == [
        "Project A",
        "Step 0",
        "Measurement",
        "Profile_1",
    ]


def test_missing_saved_nodes_are_reported(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.select(_path_to_submatrix(controller)[-1])
    controller.close()
    gone = build_tree(FakeOds())
    gone.instances["SubMatrix"] = [i for i in gone.instances["SubMatrix"] if i.iid != 200]
    gone.instances["TestStep"] = [i for i in gone.instances["TestStep"] if i.iid != 10]
    reopened = WorkbenchController(connector=lambda c, s: gone, workspace=WorkspaceStore(tmp_path / "ws.json"))
    reopened.connect()
    texts = [n.text for n in reopened.notices]
    assert any("Project A / Step 0" in t for t in texts) and any("Profile_1" in t for t in texts)
    assert set(reopened.branches) == {"", "Project:1"} and not reopened.groups


def test_legacy_workspace_infers_selected_path_from_expanded_branches(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.select(_path_to_submatrix(controller)[-1])
    controller.close()
    store = WorkspaceStore(tmp_path / "ws.json")
    saved = store.load()
    assert saved is not None
    saved.groups["SubMatrix:200"].path = []
    store.save(saved)

    reopened = WorkbenchController(connector=lambda c, s: build_tree(FakeOds()), workspace=store)
    reopened.connect()
    assert [node.name for node in reopened.groups["SubMatrix:200"].path] == [
        "Project A",
        "Step 0",
        "Measurement",
        "Profile_1",
    ]


def test_stale_saved_path_is_not_shown_as_current(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    controller.select(_path_to_submatrix(controller)[-1])
    controller.close()

    moved = build_tree(FakeOds())
    moved.instances["SubMatrix"][0].parent = 999
    reopened = WorkbenchController(connector=lambda c, s: moved, workspace=WorkspaceStore(tmp_path / "ws.json"))
    reopened.connect()
    assert reopened.groups["SubMatrix:200"].path == ()


def test_other_connection_context_is_not_restored(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    _path_to_submatrix(controller)
    controller.close()
    reopened = WorkbenchController(
        connector=lambda c, s: build_tree(FakeOds()), workspace=WorkspaceStore(tmp_path / "ws.json")
    )
    reopened.set_profile(Config("other", "https://h/api", "basic", username="someone-else"))
    reopened.connect()
    assert set(reopened.branches) == {""}


def test_corrupt_workspace_disables_saving_until_reset(fake_ods: FakeOds, tmp_path: Path) -> None:
    path = tmp_path / "ws.json"
    path.write_text("{broken", encoding="utf-8")
    controller = _controller(fake_ods, tmp_path)
    assert controller.workspace_error is not None and controller.notices[0].level == "error"
    controller.connect()
    controller.flush_workspace()
    assert path.read_text(encoding="utf-8") == "{broken"
    controller.reset_workspace()
    controller.expand(controller.tree_rows()[0].path)
    controller.flush_workspace()
    assert '"Project:1"' not in path.read_text(encoding="utf-8")  # only expanded paths are stored
    assert '"Project"' in path.read_text(encoding="utf-8")


def test_connection_failure_is_reported(tmp_path: Path) -> None:
    def fail(config: Config, secret: str | None) -> FakeOds:
        raise RuntimeError("401 Unauthorized")

    controller = WorkbenchController(connector=fail)
    controller.set_profile(PROFILE)
    controller.connect()
    assert controller.status == "disconnected" and "401" in controller.notices[-1].text


def test_profile_cannot_change_while_connected(fake_ods: FakeOds, tmp_path: Path) -> None:
    controller = _controller(fake_ods, tmp_path)
    controller.connect()
    with pytest.raises(RuntimeError, match="Disconnect"):
        controller.set_profile(Config("x", "https://other/api", "basic", username="u"))
