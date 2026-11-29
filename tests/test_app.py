from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import Channel, FakeOds, build_tree

from odsblick.app import OdsblickApp, create_app
from odsblick.connections import Config
from odsblick.controller import ImmediateRunner, TreeRow, WorkbenchController
from odsblick.hierarchy import NodeRef
from odsblick.workspace import WorkspaceStore


@pytest.fixture
def app(fake_ods: FakeOds, tmp_path: Path) -> OdsblickApp:
    controller = WorkbenchController(
        runner=ImmediateRunner(),
        connector=lambda config, secret: fake_ods,
        workspace=WorkspaceStore(tmp_path / "ws.json"),
    )
    return create_app(controller=controller)


def _click(app: OdsblickApp, text: str, column: str = "item") -> None:
    rows = list(app.tree.value["item"])
    index = next(i for i, item in enumerate(rows) if item.strip().endswith(text))
    app._on_tree_click(SimpleNamespace(row=index, column=column))


def _connect(app: OdsblickApp) -> None:
    app.name_input.value, app.url_input.value = "demo", "https://h/api"
    app.auth_select.value, app.username_input.value = "basic", "u"
    app.secret_input.value = "pw"
    app.connect_button.clicks += 1


def test_tree_uses_text_formatters_before_and_after_loading(app: OdsblickApp) -> None:
    model = app.tree.get_root()

    def assert_text_columns() -> None:
        assert {column.field: column.formatter["type"] for column in model.properties_with_values()["columns"]} == {
            "item": "StringFormatter",
            "select": "StringFormatter",
            "info": "StringFormatter",
        }

    assert_text_columns()
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    assert_text_columns()
    data = model.properties_with_values()["source"].data
    assert any("Profile_1" in item for item in data["item"])
    assert "☐" in data["select"]
    assert "ⓘ" in data["info"]

    app.disconnect_button.clicks += 1
    assert_text_columns()
    empty_model = app.tree.get_root()
    assert all(
        column.formatter["type"] == "StringFormatter" for column in empty_model.properties_with_values()["columns"]
    )


def test_tree_displays_symbols_for_ods_base_types(app: OdsblickApp, monkeypatch: pytest.MonkeyPatch) -> None:
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement", "Profile_1"):
        _click(app, name)

    items = list(app.tree.value["item"])
    for symbol, name in (
        ("🧪", "Project A"),
        ("📁", "Step 0"),
        ("📈", "Measurement"),
        ("▦", "Profile_1"),
        ("∿", "U_q"),
    ):
        assert any(item.strip().endswith(f"{symbol} {name}") for item in items)

    project = next(row for row in app._rows if row.text == "Project A")
    assert project.node is not None
    uppercase_node = replace(project.node, base_name="AOTEST")
    unknown_node = replace(project.node, base_name="AoOther", name="Other")
    monkeypatch.setattr(
        app.controller,
        "tree_rows",
        lambda: [
            replace(project, path=(uppercase_node,)),
            replace(project, text="Other", path=(unknown_node,)),
            TreeRow("loading", "", 0, "Loading …"),
        ],
    )
    app._render_tree()
    items = list(app.tree.value["item"])
    assert items[0].endswith("🧪 Project A")
    assert items[1].endswith("◇ Other")
    assert items[2].strip() == "Loading …"


def test_full_workflow_through_widgets(app: OdsblickApp) -> None:
    _connect(app)
    assert app.controller.connected and app.secret_input.value == ""
    assert app.connect_button.disabled and not app.disconnect_button.disabled
    assert app.url_input.disabled
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    assert "Measurement" in app.breadcrumb.object
    _click(app, "Profile_1", column="select")
    assert list(app.tree.value["select"]).count("☑") == 1
    view = app._group_views["SubMatrix:200"]
    assert view.card in app.groups_column.objects
    assert view.card.title == "Project A / Step 0 / Measurement / Profile_1 — ID: 200 — 1,000 rows"
    assert view.axis.value == "Time" and view.channels.options == ["U_q", "Torque"]
    assert not view.status.visible and not view.notices.visible

    view.channels.value = ["U_q", "Torque"]
    view.count.value = 200
    assert app.controller.groups["SubMatrix:200"].channels == ("U_q", "Torque")
    assert "fits" in view.estimate.object
    view.load_button.clicks += 1
    assert view.plot.object is not None and view.status.visible and "200 rows" in view.status.object
    assert "used" in app.memory.object

    view.mode.value = "subplots"
    assert view.plot.object is not None
    view.unload_button.clicks += 1
    assert view.plot.object is None and app.controller.store.resident_bytes > 0
    assert app.controller.store.pinned_bytes == 0
    assert not view.status.visible and not view.notices.visible
    view.remove_button.clicks += 1
    assert app.groups_column.objects == [app.groups_placeholder]


def test_connection_sidebar_collapses_after_connecting_and_reopens_on_disconnect(app: OdsblickApp) -> None:
    expanded_width = app.connection_sidebar.width
    assert expanded_width is not None
    assert not app.connection_sidebar.collapsed

    _connect(app)
    assert app.connection_sidebar.collapsed
    assert app.connection_sidebar.width is not None and app.connection_sidebar.width <= 40
    assert app.connection_sidebar.title == ""

    app.connection_sidebar.collapsed = False
    assert app.connection_sidebar.width == expanded_width
    assert app.connection_sidebar.title == "odsblick"
    assert app.connect_button.disabled and not app.disconnect_button.disabled

    app.disconnect_button.clicks += 1
    assert not app.connection_sidebar.collapsed
    assert app.connection_sidebar.width == expanded_width
    assert app.connection_sidebar.title == "odsblick"


def test_connection_sidebar_reopens_when_connection_fails(tmp_path: Path) -> None:
    def fail(config: Config, secret: str | None) -> FakeOds:
        raise RuntimeError("401 Unauthorized")

    controller = WorkbenchController(
        runner=ImmediateRunner(),
        connector=fail,
        workspace=WorkspaceStore(tmp_path / "ws.json"),
    )
    app = create_app(controller=controller)
    expanded_width = app.connection_sidebar.width
    assert expanded_width is not None
    app.controller.set_profile(Config("demo", "https://h/api", "basic", username="u"))
    app.connection_sidebar.collapsed = True

    app.controller.connect("secret")

    assert app.controller.status == "disconnected"
    assert not app.connection_sidebar.collapsed
    assert app.connection_sidebar.width == expanded_width
    assert "401" in app.notice_log.object
    app.close()


def _show_columns(app: OdsblickApp) -> None:
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement", "Profile_1"):
        _click(app, name)


def test_preview_is_opt_in_and_explicit_action_reuses_cache(app: OdsblickApp, fake_ods: FakeOds) -> None:
    _show_columns(app)
    _click(app, "U_q")
    assert not app.auto_preview.value and not app.preview_card.visible and not fake_ods.bulk_calls
    assert not app.preview_button.disabled
    app.preview_button.clicks += 1
    assert app.preview_card.visible and app.preview_plot.object is not None
    assert "1,000 values" in app.preview_header.object and "200001" in app.preview_card.title
    assert not app.preview_status.visible and not app.preview_notices.visible
    assert len(fake_ods.bulk_calls) == 1 and not app.controller.groups
    app.close_preview_button.clicks += 1
    assert not app.preview_card.visible and app.preview_plot.object is None and not app.auto_preview.value
    assert app.controller.store.pinned_bytes == 0
    app.preview_button.clicks += 1
    assert len(fake_ods.bulk_calls) == 1 and app.preview_plot.object is not None


def test_preview_header_contains_range_and_limit_warning_tooltip(app: OdsblickApp, fake_ods: FakeOds) -> None:
    for channel in fake_ods.channels[200]:
        channel.values = np.arange(100_001, dtype=float)
    _show_columns(app)
    _click(app, "U_q")
    app.preview_button.clicks += 1
    assert app.preview_card.header is app.preview_header
    assert "First 100,000 values · Sample index 0–99,999" in app.preview_header.object
    assert 'title="Server ignored the value limit' in app.preview_header.object
    assert "returned 100,001 values; only 100,000 were retained." in app.preview_header.object
    assert ">!</span>" in app.preview_header.object
    assert not app.preview_status.visible and not app.preview_notices.visible
    _click(app, "Time")
    app.preview_button.clicks += 1
    assert "First 100,000 values" in app.preview_header.object
    assert ">!</span>" not in app.preview_header.object
    assert not app.preview_status.visible


def test_double_click_and_auto_preview_are_deduplicated(
    app: OdsblickApp, fake_ods: FakeOds, monkeypatch: pytest.MonkeyPatch
) -> None:
    _show_columns(app)
    monkeypatch.setattr("odsblick.app.time.monotonic", lambda: 10.0)
    _click(app, "U_q")
    _click(app, "U_q")
    assert app.preview_plot.object is not None and len(fake_ods.bulk_calls) == 1
    app.auto_preview.value = True
    _click(app, "Torque")
    _click(app, "Torque")
    assert len(fake_ods.bulk_calls) == 2 and "Torque" in app.preview_card.title
    app.auto_preview.value = False
    _click(app, "Time")
    assert len(fake_ods.bulk_calls) == 2 and app.preview_plot.object is None
    app.auto_preview.value = True
    assert len(fake_ods.bulk_calls) == 3 and app.preview_plot.object is not None
    _click(app, "Label")
    assert len(fake_ods.bulk_calls) == 3 and "known numeric type" in app.preview_status.object
    app.disconnect_button.clicks += 1
    assert app.preview_button.disabled and not app.preview_card.visible and app.preview_plot.object is None


def test_refresh_labels_displayed_plots_as_snapshots(app: OdsblickApp, fake_ods: FakeOds) -> None:
    _show_columns(app)
    _click(app, "Profile_1", column="select")
    view = app._group_views["SubMatrix:200"]
    view.channels.value = ["U_q"]
    view.load_button.clicks += 1
    _click(app, "U_q")
    app.preview_button.clicks += 1
    before = len(fake_ods.bulk_calls)
    app.refresh_button.clicks += 1
    assert "Snapshot" in view.status.object and "Snapshot" in app.preview_status.object
    assert view.plot.object is not None and app.preview_plot.object is not None
    assert len(fake_ods.bulk_calls) == before
    app.preview_button.clicks += 1
    assert "Snapshot" not in app.preview_status.object and "Snapshot" in view.status.object
    assert len(fake_ods.bulk_calls) == before + 1


def test_plot_configuration_collapses_without_hiding_plot(app: OdsblickApp) -> None:
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    _click(app, "Profile_1", column="select")
    view = app._group_views["SubMatrix:200"]
    view.channels.value = ["U_q"]
    view.count.value = 10
    view.load_button.clicks += 1
    view.channel_filter.value_input = "tor"
    plot = view.plot.object
    assert plot is not None
    assert view.card.collapsible and view.settings_card.collapsible
    assert not view.card.collapsed and not view.settings_card.collapsed
    assert view.settings_card in view.card.objects and view.plot in view.card.objects
    assert view.plot not in view.settings_card.objects

    view.settings_card.collapsed = True
    view.render()
    assert view.settings_card.collapsed and not view.card.collapsed
    assert view.plot.visible and view.plot.object is plot
    view.card.collapsed = True
    view.render()
    assert view.card.collapsed and view.settings_card.collapsed and view.plot.object is plot
    view.card.collapsed = False
    assert view.settings_card.collapsed
    view.settings_card.collapsed = False
    assert view.channel_filter.value_input == "tor" and view.channels.options == ["Torque"]
    assert app.controller.groups["SubMatrix:200"].channels == ("U_q",)
    view.channel_filter.value_input = ""
    assert view.channels.value == ["U_q"] and view.count.value == 10


def test_group_header_restores_hierarchy_after_collapse_and_renames(app: OdsblickApp, tmp_path: Path) -> None:
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    _click(app, "Profile_1", column="select")
    app._group_views["SubMatrix:200"].channels.value = ["Torque"]
    app.controller.collapse(app.controller.branches["Project:1"].path)
    assert app._group_views["SubMatrix:200"].card.title.startswith("Project A / Step 0 / Measurement / Profile_1")
    app.close()

    fresh = build_tree(FakeOds())
    fresh.instances["TestStep"][0].name = "Renamed <step>"
    controller = WorkbenchController(
        runner=ImmediateRunner(),
        connector=lambda config, secret: fresh,
        workspace=WorkspaceStore(tmp_path / "ws.json"),
    )
    reopened = create_app(controller=controller)
    _connect(reopened)
    assert reopened._group_views["SubMatrix:200"].card.title == (
        "Project A / Renamed &lt;step&gt; / Measurement / Profile_1 — ID: 200 — 1,000 rows"
    )
    assert reopened._group_views["SubMatrix:200"].channels.value == ["Torque"]
    reopened.close()


def test_group_headers_distinguish_same_name_submatrices(app: OdsblickApp, fake_ods: FakeOds) -> None:
    fake_ods.add("MeaResult", 101, "Other measurement", 11)
    fake_ods.add_submatrix(300, "Profile_1", 101, fake_ods.channels[200])
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    _click(app, "Profile_1", column="select")
    for name in ("Step 1", "Other measurement"):
        _click(app, name)
    index = next(i for i, row in enumerate(app._rows) if row.node and row.node.iid == 300)
    app._on_tree_click(SimpleNamespace(row=index, column="select"))
    assert app._group_views["SubMatrix:200"].card.title.startswith(
        "Project A / Step 0 / Measurement / Profile_1 — ID: 200"
    )
    assert app._group_views["SubMatrix:300"].card.title.startswith(
        "Project A / Step 1 / Other measurement / Profile_1 — ID: 300"
    )


def test_group_header_marks_unavailable_hierarchy(app: OdsblickApp) -> None:
    _connect(app)
    app.controller.select(NodeRef("SubMatrix", "AoSubmatrix", 200, "Profile_1"))
    assert app._group_views["SubMatrix:200"].card.title == ("Profile_1 (hierarchy unavailable) — ID: 200 — 1,000 rows")


def test_channel_filter_preserves_hidden_selection_and_widget_identity(app: OdsblickApp) -> None:
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    _click(app, "Profile_1", column="select")
    view = app._group_views["SubMatrix:200"]
    group = app.controller.groups["SubMatrix:200"]
    checkboxes = view.channels
    list_objects = list(view.channel_list.objects)

    checkboxes.value = ["Torque"]
    view.channel_filter.value_input = "U_Q"
    assert checkboxes.options == ["U_q"] and checkboxes.value == []
    checkboxes.value = ["U_q"]
    assert list(group.channels) == ["Torque", "U_q"]
    assert view.channel_count.object == "2 channels selected"
    view.channel_filter.value_input = "no matches"
    assert checkboxes.options == [] and list(group.channels) == ["Torque", "U_q"]
    view.channel_filter.value_input = "U_Q"
    view.count.value = 10
    assert view.channels is checkboxes
    assert view.channel_list.objects == list_objects
    view.channel_filter.value_input = ""
    assert set(checkboxes.value) == {"Torque", "U_q"}
    checkboxes.value = ["U_q"]
    assert list(group.channels) == ["U_q"]

    app.controller.update_group(group.id, channels=("Torque", "U_q"))
    assert set(checkboxes.value) == {"Torque", "U_q"}
    view.channel_filter.value_input = "tor"
    view.clear_channels_button.clicks += 1
    assert not group.channels and not checkboxes.value
    view.channel_filter.value_input = ""
    assert checkboxes.options == ["U_q", "Torque"] and not checkboxes.value


@pytest.mark.parametrize("count", [0, 5, 15, 20])
def test_add_all_selects_up_to_15_known_numeric_channels(app: OdsblickApp, fake_ods: FakeOds, count: int) -> None:
    values = np.arange(10, dtype=float)
    names = [f"Channel {i:02}" for i in range(count)]
    fake_ods.add_submatrix(
        300,
        "Many channels",
        100,
        [
            Channel("Time", values, independent=True),
            Channel("Label", values, datatype="DT_STRING"),
            Channel("Flag", values, datatype="DT_BOOLEAN"),
            Channel("Unknown", values, datatype=""),
            Channel("Date", values, datatype="DT_DATE"),
            *(Channel(name, values) for name in names),
        ],
    )
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    _click(app, "Many channels", column="select")
    view = app._group_views["SubMatrix:300"]
    group = app.controller.groups["SubMatrix:300"]

    selected = [names[-1], "Flag", names[2]] if count > 15 else []
    view.channels.value = selected
    expected = selected + [name for name in names if name not in selected][: 15 - len(selected)]
    assert view.add_all_button.disabled == (count == 0)
    view.add_all_button.clicks += 1
    assert list(group.channels) == expected
    assert set(view.channels.value) == set(expected)
    assert view.add_all_button.disabled
    assert group.estimate is not None
    view.add_all_button.clicks += 1
    assert list(group.channels) == expected

    if count > 15:
        app.controller.update_group(group.id, channels=tuple(names[:16]))
        view.add_all_button.clicks += 1
        assert list(group.channels) == names[:16]


def test_clear_channels_updates_selection_without_unloading_plot(app: OdsblickApp) -> None:
    _connect(app)
    for name in ("Project A", "Step 0", "Measurement"):
        _click(app, name)
    _click(app, "Profile_1", column="select")
    view = app._group_views["SubMatrix:200"]
    group = app.controller.groups["SubMatrix:200"]
    assert "numeric" in view.add_all_button.get_root().properties_with_values()["tooltip"].content
    assert "Clear" in view.clear_channels_button.get_root().properties_with_values()["tooltip"].content
    assert view.clear_channels_button.disabled
    view.add_all_button.clicks += 1
    assert not view.clear_channels_button.disabled
    view.count.value = 10
    view.load_button.clicks += 1
    dataset = group.dataset
    assert dataset is not None

    view.clear_channels_button.clicks += 1
    assert group.channels == () and view.channels.value == []
    assert view.clear_channels_button.disabled and not view.add_all_button.disabled
    assert group.estimate is not None and "Select at least one channel." in group.estimate.problems
    assert group.dataset is dataset

    view.add_all_button.clicks += 1
    assert group.channels == ("U_q", "Torque")
    assert not view.clear_channels_button.disabled


def test_profile_import_and_validation_errors(app: OdsblickApp) -> None:
    app.profile_file.filename = "srv.ods-pilot.con.toml"
    app.profile_file.value = (
        b'name = "srv"\nurl = "https://x/api"\nauth_type = "oidc"\n'
        b'client_id = "cid"\nredirect_uri = "http://127.0.0.1:1"\n'
    )
    assert (app.name_input.value, app.auth_select.value, app.client_id_input.value) == ("srv", "oidc", "cid")
    assert app.client_id_input.visible and not app.username_input.visible and not app.secret_input.visible

    app.profile_file.filename = "x.json"
    app.profile_file.value = b'{"name": "x", "url": "u", "auth_type": "basic", "username": "u", "password": "secret!"}'
    assert "password" in app.notice_log.object and "secret!" not in app.notice_log.object

    app.url_input.value = ""
    app.connect_button.clicks += 1
    assert not app.controller.connected and "url" in app.notice_log.object


@pytest.mark.parametrize(("field", "message"), [("name_input", "name"), ("url_input", "url")])
def test_missing_profile_text_is_reported(app: OdsblickApp, field: str, message: str) -> None:
    app.name_input.value, app.url_input.value, app.username_input.value = "demo", "https://h/api", "u"
    getattr(app, field).value = None
    app.connect_button.clicks += 1
    assert not app.controller.connected
    assert f"non-empty {message}" in app.notice_log.object


def test_large_branch_renders_bounded_rows(tmp_path: Path) -> None:
    fake = build_tree(FakeOds())
    for i in range(20_000):
        fake.add("TestStep", 10_000 + i, f"Run {i:05d}", 2)
    controller = WorkbenchController(runner=ImmediateRunner(), connector=lambda c, s: fake, page_size=100)
    app = create_app(controller=controller)
    _connect(app)
    _click(app, "Project B")
    assert len(app.tree.value) <= 100 + 3
    assert "1–100 (20000 children)" in app.window_info.object
    app.next_button.clicks += 1
    assert "101–200" in app.window_info.object
    app.filter_input.value = "19999"
    assert any("Run 19999" in item for item in app.tree.value["item"])
    app.close()


def test_disconnect_and_close_release_session(app: OdsblickApp, fake_ods: FakeOds) -> None:
    _connect(app)
    _click(app, "Project A")
    app.disconnect_button.clicks += 1
    assert fake_ods.closed and len(app.tree.value) == 0 and not app.connect_button.disabled
    app.close()
    assert app.controller._closed
