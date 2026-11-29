"""Panel user interface for odsblick. Rendering and event wiring only; behavior lives in the controller."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from html import escape
from itertools import islice
from pathlib import Path
from typing import Any

import pandas as pd
import panel as pn

from .connections import Config, ConnectionConfigError, parse_profile_text, profile_from_mapping
from .controller import Connector, Group, ThreadRunner, TreeRow, WorkbenchController
from .data import SAMPLE_INDEX_AXIS, format_bytes
from .plotting import build_plot, build_preview_plot
from .workspace import WorkspaceStore

_AUTH_FIELDS = {
    "basic": ("username",),
    "m2m": ("token_endpoint", "client_id", "scope"),
    "oidc": ("client_id", "redirect_uri", "webfinger_path_prefix", "redirect_url_allow_insecure"),
}
_NO_AXIS = "__choose__"
_SAMPLE_INDEX_LABEL = "Sample index (no time axis)"
_ADD_ALL_LIMIT = 15
_CONNECTION_SIDEBAR_WIDTH = 380
_CONNECTION_SIDEBAR_COLLAPSED_WIDTH = 36
_TREE_SYMBOLS = {
    "aotest": ("🧪", "Test"),
    "aosubtest": ("📁", "Subtest"),
    "aomeasurement": ("📈", "Measurement"),
    "aosubmatrix": ("▦", "Submatrix"),
    "aolocalcolumn": ("∿", "Local column"),
}


class OdsblickApp:
    """One application instance (server session or notebook cell). Call :meth:`close` when done."""

    def __init__(self, controller: WorkbenchController, *, flush_interval_s: float = 1.0) -> None:
        self.controller = controller
        self._lock = threading.RLock()
        self._syncing = False
        self._rows: list[TreeRow] = []
        self._group_views: dict[str, _GroupView] = {}
        self._context_variables: dict[str, str] = {}
        self._flush_interval_s = flush_interval_s
        self._last_flush = 0.0
        self._shown_notices = len(controller.notices)
        self._periodic: Any = None
        self._last_column_click: tuple[tuple[str, int], float] | None = None
        self._preview_plot_key: tuple[Any, ...] | None = None
        self._build_connection()
        self._build_hierarchy()
        self._build_groups()
        self.connection_sidebar = pn.Card(
            self.connection_card,
            self.memory,
            self.notice_log,
            self.reset_button,
            title="odsblick",
            collapsible=True,
            collapsed=False,
            width=_CONNECTION_SIDEBAR_WIDTH,
        )
        self.connection_sidebar.param.watch(self._resize_connection_sidebar, "collapsed")
        self._unsubscribe = controller.subscribe(self._on_change)
        self.layout = pn.Row(
            self.connection_sidebar,
            pn.Column(self.hierarchy_card, self.preview_card, self.inspection_card, width=480),
            pn.Column(self.groups_column, sizing_mode="stretch_width", min_width=500),
            sizing_mode="stretch_width",
        )
        self._sync_profile_fields(controller.profile)
        self._render_all()

    # ------------------------------------------------------------------ construction
    def _build_connection(self) -> None:
        w = pn.widgets
        self.profile_file = w.FileInput(accept=".json,.toml", label="Import profile (JSON/TOML)")
        self.name_input = w.TextInput(label="Name", placeholder="My server")
        self.url_input = w.TextInput(label="URL", placeholder="https://server/api")
        self.auth_select = w.Select(label="Authentication", options=["basic", "m2m", "oidc"], value="basic")
        self.username_input = w.TextInput(label="Username")
        self.client_id_input = w.TextInput(label="Client ID")
        self.token_endpoint_input = w.TextInput(label="Token endpoint")
        self.scope_input = w.TextInput(label="Scope (comma separated)")
        self.redirect_uri_input = w.TextInput(label="Redirect URI", value="http://127.0.0.1:12345")
        self.webfinger_input = w.TextInput(label="WebFinger path prefix")
        self.insecure_redirect = w.Checkbox(label="Allow insecure redirect URL", value=False)
        self.verify_certificate = w.Checkbox(label="Verify TLS certificate", value=True)
        self.secret_input = w.PasswordInput(
            label="Password / client secret", placeholder="empty: use OS keyring (service ods-pilot)"
        )
        self.connect_button = w.Button(label="Connect", color="primary")
        self.disconnect_button = w.Button(label="Disconnect", color="default")
        self.status = pn.pane.Markdown("Not connected")
        self._auth_widgets = {
            "username": self.username_input,
            "client_id": self.client_id_input,
            "token_endpoint": self.token_endpoint_input,
            "scope": self.scope_input,
            "redirect_uri": self.redirect_uri_input,
            "webfinger_path_prefix": self.webfinger_input,
            "redirect_url_allow_insecure": self.insecure_redirect,
        }
        self.profile_file.param.watch(self._guard(self._on_profile_file), "value")
        self.auth_select.param.watch(lambda _: self._update_auth_visibility(), "value")
        self.connect_button.on_click(self._guard(self._on_connect))
        self.disconnect_button.on_click(self._guard(lambda _: self.controller.disconnect()))
        self.connection_card = pn.Card(
            self.profile_file,
            self.name_input,
            self.url_input,
            self.auth_select,
            *self._auth_widgets.values(),
            self.verify_certificate,
            self.secret_input,
            pn.Row(self.connect_button, self.disconnect_button),
            self.status,
            title="Connection",
            collapsible=True,
        )
        self.memory = pn.pane.Markdown("")
        self.notice_log = pn.pane.Markdown("", max_height=260, styles={"overflow-y": "auto"})
        self.reset_button = w.Button(label="Reset saved workspace", color="warning")
        self.reset_button.on_click(self._guard(lambda _: self.controller.reset_workspace()))
        self._update_auth_visibility()

    def _build_hierarchy(self) -> None:
        w = pn.widgets
        self.breadcrumb = pn.pane.HTML(
            "",
            height=20,
            margin=(0, 5),
            sizing_mode="stretch_width",
            styles={"font-size": "12px", "white-space": "nowrap", "overflow": "hidden", "text-overflow": "ellipsis"},
        )
        self.filter_input = w.TextInput(
            label="",
            placeholder="Search focused branch …",
            description="Search in the focused branch",
            sizing_mode="stretch_width",
            min_width=100,
            margin=(0, 5),
        )
        self.prev_button = w.Button(label="◀", description="Previous page", width=32, height=28, margin=(0, 2))
        self.next_button = w.Button(label="▶", description="Next page", width=32, height=28, margin=(0, 2))
        self.refresh_button = w.Button(
            label="⟳",
            description="Refresh focused branch and invalidate cached data",
            width=32,
            height=28,
            margin=(0, 2),
        )
        self.window_info = pn.pane.Markdown(
            "", margin=(0, 5), sizing_mode="stretch_width", styles={"font-size": "12px"}
        )
        self.tree = w.Tabulator(
            pd.DataFrame({"item": [], "select": [], "info": []}, dtype=object),
            show_index=False,
            disabled=True,
            selectable=False,
            sortable=False,
            header_filters=False,
            layout="fit_columns",
            widths={"item": 340, "select": 50, "info": 40},
            titles={"item": "Hierarchy", "select": "Plot", "info": ""},
            height=280,
            pagination=None,
        )
        self.filter_input.param.watch(self._guard(self._on_filter), "value")
        self.prev_button.on_click(self._guard(lambda _: self.controller.page(self.controller.focus, -1)))
        self.next_button.on_click(self._guard(lambda _: self.controller.page(self.controller.focus, 1)))
        self.refresh_button.on_click(self._guard(lambda _: self.controller.refresh(self.controller.focus)))
        self.tree.on_click(self._guard(self._on_tree_click))
        self.auto_preview = w.Checkbox(label="Auto preview", value=False, margin=(4, 5))
        self.preview_button = w.Button(label="Preview selected", disabled=True, width=125, margin=(0, 5))
        self.auto_preview.param.watch(self._guard(lambda e: self.controller.set_preview_enabled(bool(e.new))), "value")
        self.preview_button.on_click(self._guard(lambda _: self.controller.request_preview()))
        self.hierarchy_card = pn.Card(
            self.breadcrumb,
            pn.Row(
                self.filter_input, self.auto_preview, self.preview_button, margin=0, sizing_mode="stretch_width"
            ),
            pn.Row(
                self.prev_button,
                self.next_button,
                self.window_info,
                self.refresh_button,
                margin=(3, 5),
                sizing_mode="stretch_width",
            ),
            self.tree,
            title="Hierarchy",
            collapsible=False,
            margin=(0, 5),
        )
        self.inspection = pn.pane.Markdown("Click ⓘ to show details.")
        self.inspection_card = pn.Card(self.inspection, title="Details", collapsed=True)
        self.preview_header = pn.pane.HTML("", margin=(3, 0), sizing_mode="stretch_width")
        self.preview_status = pn.pane.Markdown("", margin=(0, 5), visible=False)
        self.preview_plot = pn.pane.HoloViews(None, linked_axes=False)
        self.preview_notices = pn.pane.Markdown("", margin=(0, 5), visible=False)
        self.close_preview_button = w.Button(label="Close preview")
        self.close_preview_button.on_click(self._guard(lambda _: self.controller.close_preview()))
        self.preview_card = pn.Card(
            self.preview_status,
            self.preview_notices,
            self.preview_plot,
            self.close_preview_button,
            title="Local-column preview",
            header=self.preview_header,
            visible=False,
            collapsible=False,
        )

    def _build_groups(self) -> None:
        self.groups_placeholder = pn.pane.Markdown("Select submatrices in the hierarchy (☐) to plot them.")
        self.groups_column = pn.Column(self.groups_placeholder, sizing_mode="stretch_width")

    # ------------------------------------------------------------------ event plumbing
    def _guard(self, handler: Callable[[Any], None]) -> Callable[[Any], None]:
        def wrapped(event: Any) -> None:
            if self._syncing:
                return
            with self._lock:
                handler(event)

        return wrapped

    def post(self, callback: Callable[[], None]) -> None:
        """Deliver a worker result on the document's event loop (or inline, serialized, in notebooks)."""

        def locked() -> None:
            with self._lock:
                callback()

        doc = getattr(self, "_doc", None)
        if doc is not None and doc.session_context is not None:
            doc.add_next_tick_callback(locked)
        else:
            locked()

    def _on_change(self, topic: str) -> None:
        if topic == "connection":
            self._render_connection()
        elif topic == "tree":
            self._render_tree()
        elif topic == "groups":
            self._render_groups()
        elif topic.startswith("group:"):
            view = self._group_views.get(topic[6:])
            if view is not None:
                view.render()
            self._render_memory()
        elif topic == "inspection":
            self._render_inspection()
        elif topic == "preview":
            self._render_preview()
            self._render_memory()
        elif topic == "notices":
            self._render_notices()
        if self.controller.dirty and time.monotonic() - self._last_flush >= self._flush_interval_s:
            self.flush()

    def flush(self) -> None:
        self._last_flush = time.monotonic()
        self.controller.flush_workspace()

    # ------------------------------------------------------------------ connection
    def _update_auth_visibility(self) -> None:
        visible = set(_AUTH_FIELDS[self.auth_select.value])
        for field, widget in self._auth_widgets.items():
            widget.visible = field in visible
        self.secret_input.visible = self.auth_select.value in ("basic", "m2m")

    def _on_profile_file(self, event: Any) -> None:
        if not event.new:
            return
        suffix = Path(self.profile_file.filename or "").suffix
        try:
            text = event.new.decode("utf-8-sig") if isinstance(event.new, bytes) else str(event.new)
            config = parse_profile_text(text, suffix=suffix)
        except (ConnectionConfigError, UnicodeDecodeError) as exc:
            self.controller.notify("error", f"Profile import failed: {exc}")
            return
        self._sync_profile_fields(config)
        self.controller.notify("info", f"Imported profile '{config.name}'.")

    def _sync_profile_fields(self, config: Config | None) -> None:
        if config is None:
            return
        self._syncing = True
        try:
            self._context_variables = dict(config.context_variables)
            self.name_input.value = config.name
            self.url_input.value = config.url
            self.auth_select.value = config.auth_type if config.auth_type in _AUTH_FIELDS else "basic"
            self.username_input.value = config.username
            self.client_id_input.value = config.client_id
            self.token_endpoint_input.value = config.token_endpoint
            self.scope_input.value = ", ".join(config.scope)
            self.redirect_uri_input.value = config.redirect_uri
            self.webfinger_input.value = config.webfinger_path_prefix
            self.insecure_redirect.value = config.redirect_url_allow_insecure
            self.verify_certificate.value = config.verify_certificate
        finally:
            self._syncing = False
        self._update_auth_visibility()

    def profile_from_fields(self) -> Config:
        auth = self.auth_select.value
        data: dict[str, Any] = {
            "name": (self.name_input.value or "").strip(),
            "url": (self.url_input.value or "").strip(),
            "auth_type": auth,
            "verify_certificate": bool(self.verify_certificate.value),
            "context_variables": dict(self._context_variables),
        }
        for field in _AUTH_FIELDS[auth]:
            widget = self._auth_widgets[field]
            if field == "scope":
                data[field] = [s.strip() for s in str(widget.value).split(",") if s.strip()]
            elif field == "redirect_url_allow_insecure":
                data[field] = bool(widget.value)
            else:
                data[field] = str(widget.value).strip()
        return profile_from_mapping(data)

    def _resize_connection_sidebar(self, event: Any) -> None:
        self._update_connection_sidebar(bool(event.new))

    def _set_connection_sidebar_collapsed(self, collapsed: bool) -> None:
        self.connection_sidebar.collapsed = collapsed
        self._update_connection_sidebar(collapsed)

    def _update_connection_sidebar(self, collapsed: bool) -> None:
        self.connection_sidebar.width = (
            _CONNECTION_SIDEBAR_COLLAPSED_WIDTH if collapsed else _CONNECTION_SIDEBAR_WIDTH
        )
        self.connection_sidebar.title = "" if collapsed else "odsblick"

    def _on_connect(self, _: Any) -> None:
        try:
            profile = self.profile_from_fields()
        except ConnectionConfigError as exc:
            self.controller.notify("error", str(exc))
            return
        secret = self.secret_input.value or None
        self._syncing = True
        try:
            self.secret_input.value = ""  # never keep secrets in widget state
        finally:
            self._syncing = False
        if self.controller.profile is None or self.controller.profile.portable() != profile.portable():
            self.controller.set_profile(profile)
        self.controller.connect(secret)

    def _render_connection(self) -> None:
        c = self.controller
        self.status.object = f"**{c.status_text}**"
        disconnected = c.status == "disconnected"
        self.connect_button.disabled = not disconnected
        self.disconnect_button.disabled = disconnected
        for widget in (self.profile_file, self.name_input, self.url_input, self.auth_select, self.verify_certificate):
            widget.disabled = not disconnected
        for auth_widget in self._auth_widgets.values():
            auth_widget.disabled = not disconnected
        self.secret_input.disabled = not disconnected
        self._set_connection_sidebar_collapsed(c.status == "connected")
        self._last_column_click = None
        self._render_preview()

    # ------------------------------------------------------------------ hierarchy
    def _on_filter(self, event: Any) -> None:
        self.controller.set_filter(self.controller.focus, str(event.new))

    def _on_tree_click(self, event: Any) -> None:
        if event.row is None or not 0 <= event.row < len(self._rows):
            return
        row = self._rows[event.row]
        if row.kind != "node":
            self.controller.set_focus(row.branch_id)
            return
        node = row.node
        assert node is not None
        if event.column == "item":
            self.controller.focus_preview(row.path)
            if node.base_name.casefold() == "aolocalcolumn":
                now = time.monotonic()
                previous = self._last_column_click
                self._last_column_click = (node.key, now)
                if previous is not None and previous[0] == node.key and now - previous[1] <= 0.5:
                    self._last_column_click = None
                    self.controller.request_preview()
                return
            self._last_column_click = None
        if event.column == "select" and row.selectable:
            self.controller.toggle_selection(node, path=row.path)
        elif event.column == "info":
            self.controller.inspect(node)
        elif row.expandable:
            self.controller.toggle(row.path)
        else:
            self.controller.set_focus(row.branch_id)

    def _render_tree(self) -> None:
        c = self.controller
        self._rows = c.tree_rows()
        items, selects, infos = [], [], []
        for row in self._rows:
            indent = "\u2003" * row.depth
            if row.kind == "node":
                node = row.node
                assert node is not None
                marker = ("▾ " if row.expanded else "▸ ") if row.expandable else "· "
                symbol = _TREE_SYMBOLS.get(node.base_name.casefold(), ("◇", ""))[0]
                items.append(f"{indent}{marker}{symbol} {row.text}")
                selects.append(("☑" if row.selected else "☐") if row.selectable else "")
                infos.append("ⓘ")
            else:
                items.append(f"{indent}\u2003{row.text}")
                selects.append("")
                infos.append("")
        self.tree.value = pd.DataFrame({"item": items, "select": selects, "info": infos}, dtype=object)
        view = c.branches.get(c.focus)
        self._syncing = True
        try:
            self.filter_input.value = view.filter_text if view else ""
        finally:
            self._syncing = False
        if view is None:
            self.breadcrumb.object = "" if not c.connected else "Root"
            self.window_info.object = ""
            for button in (self.prev_button, self.next_button, self.refresh_button):
                button.disabled = True
            return
        crumbs = " / ".join(n.name for n in view.path) or "Root"
        self.breadcrumb.object = f'<span title="{escape(crumbs, quote=True)}"><b>Branch:</b> {escape(crumbs)}</span>'
        window = view.window
        self.prev_button.disabled = window is None or not window.has_previous
        self.next_button.disabled = window is None or not window.has_more
        self.refresh_button.disabled = False
        if window is None:
            self.window_info.object = "Loading …" if view.loading else ""
        else:
            shown = f"{window.offset + 1 if window.items else 0}–{window.offset + len(window.items)}"
            extra = f" of {window.matching} matching" if window.filter_text else ""
            self.window_info.object = f"{shown}{extra} ({window.total} children)"

    def _render_inspection(self) -> None:
        inspection = self.controller.inspection
        if inspection is None:
            self.inspection.object = "Click ⓘ to show details."
            return
        node, info = inspection
        lines = [f"**{node.entity}** `{node.iid}`", "", "| Attribute | Value |", "|---|---|"]
        for key, value in info.items():
            text = str(value).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {key} | {text[:200]} |")
        self.inspection.object = "\n".join(lines)
        self.inspection_card.collapsed = False

    def _render_preview(self) -> None:
        preview = self.controller.preview
        self._syncing = True
        try:
            self.auto_preview.value = preview.enabled
        finally:
            self._syncing = False
        self.preview_button.disabled = not self.controller.connected or not preview.path
        self.preview_card.visible = preview.visible
        if not preview.visible:
            self._last_column_click = None
        node = preview.path[-1] if preview.path else None
        self.preview_card.title = (
            f"Preview: {node.name} — ID: {node.iid}" if node is not None else "Local-column preview"
        )
        status = []
        if preview.busy:
            status.append("Loading preview …")
        if preview.error:
            status.append(preview.error)
        if preview.message:
            status.append(preview.message)
        dataset = preview.dataset
        summary, warning = "", ""
        if dataset is not None:
            summary = f"First {len(dataset.frame):,} values · Sample index 0–{len(dataset.frame) - 1:,}"
            if dataset.notices:
                tooltip = escape("\n".join(dataset.notices), quote=True)
                warning = (
                    f'<span title="{tooltip}" role="img" aria-label="Warning: {tooltip}" tabindex="0" '
                    'style="color: #a65d00; font-weight: bold; cursor: help;">!</span>'
                )
            if not dataset.reusable:
                status.append("**Snapshot — refreshed data has not been loaded.**")
        self.preview_header.object = (
            '<div style="display: flex; align-items: center; gap: 8px;">'
            f'<h3 style="margin: 0;">{escape(self.preview_card.title)}</h3>{warning}</div>'
            f'<div style="font-size: 12px;">{summary}</div>'
        )
        self.preview_status.object = "\n\n".join(status)
        self.preview_status.visible = bool(status)
        key = None if dataset is None else dataset.key
        if key == self._preview_plot_key:
            return
        self._preview_plot_key = key
        self.preview_plot.object = None
        self.preview_notices.object = ""
        self.preview_notices.visible = False
        if dataset is not None:
            result = build_preview_plot(dataset)
            self.preview_plot.object = result.plot
            notices = tuple(notice for notice in result.notices if notice not in dataset.notices)
            self.preview_notices.object = "\n\n".join(notices)
            self.preview_notices.visible = bool(notices)

    # ------------------------------------------------------------------ groups
    def _render_groups(self) -> None:
        groups = self.controller.groups
        for group_id in [g for g in self._group_views if g not in groups]:
            self._group_views.pop(group_id).dispose()
        for group_id, group in groups.items():
            view = self._group_views.get(group_id)
            if view is None or view.group is not group:
                if view is not None:
                    view.dispose()
                self._group_views[group_id] = _GroupView(self, group)
        cards = [v.card for v in self._group_views.values()]
        if cards:
            self.groups_column.objects = cards
        else:
            self.groups_column.objects = [self.groups_placeholder]
        for view in self._group_views.values():
            view.render()
        self._render_memory()

    def _render_memory(self) -> None:
        c = self.controller
        self.memory.object = f"**Loaded data:** {c.memory_text()}"

    def _render_notices(self) -> None:
        notices = self.controller.notices
        icons = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}
        self.notice_log.object = "\n\n".join(f"{icons[n.level]} {n.text}" for n in reversed(notices[-8:]))
        new = notices[self._shown_notices :] if self._shown_notices <= len(notices) else notices[-1:]
        self._shown_notices = len(notices)
        toasts = getattr(pn.state, "notifications", None)
        if toasts is not None:
            for notice in new:
                getattr(toasts, notice.level)(notice.text, duration=6000 if notice.level != "error" else 0)

    def _render_all(self) -> None:
        self._render_connection()
        self._render_tree()
        self._render_groups()
        self._render_notices()
        self._render_inspection()
        self._render_preview()

    # ------------------------------------------------------------------ lifecycle
    def attach_session(self) -> None:
        """Bind to the current Bokeh document (server or notebook) for thread-safe updates and cleanup."""
        doc = pn.state.curdoc
        self._doc = doc
        if doc is not None and doc.session_context is not None:
            pn.state.on_session_destroyed(lambda _ctx: self.close())
            try:
                self._periodic = pn.state.add_periodic_callback(self._periodic_flush, period=2000)
            except Exception:  # periodic callbacks are unavailable outside a running server/kernel loop
                self._periodic = None

    def _periodic_flush(self) -> None:
        with self._lock:
            if self.controller.dirty:
                self.flush()

    def close(self) -> None:
        with self._lock:
            if self._periodic is not None:
                self._periodic.stop()
                self._periodic = None
            self._unsubscribe()
            for view in self._group_views.values():
                view.dispose()
            self._group_views.clear()
            self.preview_plot.object = None
            self.controller.close()

    def __panel__(self) -> pn.viewable.Viewable:
        return self.layout

    def servable(self, title: str = "odsblick") -> pn.viewable.Viewable:
        return self.layout.servable(title=title)

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> Any:
        return self.layout._repr_mimebundle_(include, exclude)


class _GroupView:
    """Card with channel/axis/range controls, estimate and plot for one selected submatrix."""

    def __init__(self, app: OdsblickApp, group: Group) -> None:
        self.app, self.group = app, group
        w = pn.widgets
        self.channel_filter = w.TextInput(label="Channels", placeholder="Filter channels", sizing_mode="stretch_width")
        self.channel_count = pn.pane.Markdown("0 channels selected", margin=(0, 5))
        self.channels = w.CheckBoxGroup(options=[], value=[], margin=(0, 5), sizing_mode="stretch_width")
        self.channel_list = pn.Column(
            self.channels, height=160, scroll=True, sizing_mode="stretch_width", margin=(0, 5)
        )
        self._channel_names: tuple[str, ...] = ()
        self.add_all_button = w.Button(
            label="⊞",
            description="Add all known numeric channels (up to 15 total), keeping existing selections.",
            width=32,
            height=34,
            align="end",
            margin=(0, 4, 5, 0),
        )
        self.clear_channels_button = w.Button(
            label="✕",
            description="Clear selected channels.",
            width=32,
            height=34,
            align="end",
            margin=(0, 0, 5, 0),
        )
        self.axis = w.Select(label="Axis", options={}, width=180)
        self.start = w.IntInput(label="First row", value=0, start=0, step=1000, width=160)
        self.count = w.IntInput(label="Row count (0 = all remaining)", value=0, start=0, step=1000, width=220)
        self.mode = w.RadioButtonGroup(
            label="View", options={"Normalized overlay": "normalized", "Subplots (units)": "subplots"}
        )
        self.estimate = pn.pane.Markdown("", margin=(0, 5))
        self.status = pn.pane.Markdown("", visible=False, margin=(0, 5))
        self.load_button = w.Button(label="Load & plot", color="primary")
        self.cancel_button = w.Button(label="Cancel")
        self.unload_button = w.Button(
            label="Unload", description="Remove plot; values remain cached until memory is needed."
        )
        self.remove_button = w.Button(label="Remove", color="danger")
        self.plot = pn.pane.HoloViews(None, sizing_mode="stretch_width", linked_axes=False)
        self.notices = pn.pane.Markdown("", visible=False, margin=(0, 5))
        self._plot_key: tuple[Any, ...] | None = None
        gid = group.id
        c = app.controller
        guard = app._guard
        self.channel_filter.param.watch(guard(lambda _: self._filter_channels()), "value_input")
        self.channels.param.watch(guard(self._on_channels), "value")
        self.add_all_button.on_click(guard(self._add_all_channels))
        self.clear_channels_button.on_click(guard(lambda _: c.update_group(gid, channels=())))
        self.axis.param.watch(guard(self._on_axis), "value")
        self.start.param.watch(guard(lambda e: c.update_group(gid, start=int(e.new or 0))), "value")
        self.count.param.watch(guard(lambda e: c.update_group(gid, count=int(e.new or 0))), "value")
        self.mode.param.watch(guard(lambda e: c.update_group(gid, mode=e.new)), "value")
        self.load_button.on_click(guard(lambda _: c.load_group(gid)))
        self.cancel_button.on_click(guard(lambda _: c.cancel_load(gid)))
        self.unload_button.on_click(guard(lambda _: c.unload_group(gid)))
        self.remove_button.on_click(guard(lambda _: c.deselect(gid)))
        channel_controls = pn.Column(
            pn.Row(self.channel_filter, self.add_all_button, self.clear_channels_button, sizing_mode="stretch_width"),
            self.channel_count,
            self.channel_list,
            width=300,
            min_width=250,
            margin=0,
            styles={"flex": "1 1 300px"},
        )
        plot_controls = pn.Column(
            self.axis,
            pn.FlexBox(self.start, self.count, self.mode, flex_wrap="wrap", align_items="flex-end", margin=0),
            self.estimate,
            pn.Row(self.load_button, self.cancel_button, self.unload_button, self.remove_button),
            width=450,
            min_width=300,
            margin=0,
            styles={"flex": "1 1 450px"},
        )
        self.settings_card = pn.Card(
            pn.FlexBox(channel_controls, plot_controls, flex_wrap="wrap", align_items="flex-start", margin=0),
            title="Plot configuration",
            sizing_mode="stretch_width",
        )
        self.card = pn.Card(
            self.settings_card,
            self.status,
            self.notices,
            self.plot,
            title=self._title(),
            sizing_mode="stretch_width",
        )

    def _on_axis(self, event: Any) -> None:
        if event.new != _NO_AXIS:
            self.app.controller.update_group(self.group.id, axis=event.new)

    def _on_channels(self, event: Any) -> None:
        visible = set(self.channels.options)
        selected = set(event.new)
        # A filtered checkbox group only reports visible selections.
        retained = tuple(name for name in self.group.channels if name not in visible or name in selected)
        additions = tuple(name for name in event.new if name not in retained)
        self.app.controller.update_group(self.group.id, channels=(*retained, *additions))

    def _filter_channels(self) -> None:
        text = (self.channel_filter.value_input or "").casefold()
        names = [name for name in self._channel_names if text in name.casefold()]
        syncing = self.app._syncing
        self.app._syncing = True
        try:
            if self.channels.options != names:
                self.channels.options = names
            visible = set(names)
            self.channels.value = [name for name in self.group.channels if name in visible]
        finally:
            self.app._syncing = syncing

    def _sync_channels(self, names: tuple[str, ...]) -> None:
        if self._channel_names != names:
            self._channel_names = names
            self._filter_channels()
        visible = set(self.channels.options)
        self.channels.value = [name for name in self.group.channels if name in visible]
        self.channel_count.object = f"{len(self.group.channels)} channels selected"

    def _title(self) -> str:
        group = self.group
        hierarchy = " / ".join(node.name or f"{node.entity} {node.iid}" for node in group.path)
        if not hierarchy:
            hierarchy = f"{group.node.name or group.node.entity} (hierarchy unavailable)"
        title = f"{escape(hierarchy)} — ID: {group.node.iid}"
        if group.info is not None:
            title += f" — {group.info.number_of_rows:,} rows"
        return title

    def _addable_channels(self) -> tuple[str, ...]:
        info = self.group.info
        if info is None:
            return ()
        plottable = set(info.plottable_names)
        # Unknown and boolean types may be selected manually, but are not known numeric channels.
        return tuple(
            channel.name
            for channel in info.channels
            if channel.name in plottable and channel.datatype not in ("", "DT_BOOLEAN")
        )

    def _add_all_channels(self, _: Any) -> None:
        selected = self.group.channels
        remaining = max(_ADD_ALL_LIMIT - len(selected), 0)
        available = (name for name in self._addable_channels() if name not in selected)
        additions = tuple(islice(available, remaining))
        if additions:
            self.app.controller.update_group(self.group.id, channels=(*selected, *additions))

    def render(self) -> None:
        group, app = self.group, self.app
        info = group.info
        app._syncing = True
        try:
            if info is not None:
                self._sync_channels(info.plottable_names)
                options = {name: name for name in info.independent_names}
                options[_SAMPLE_INDEX_LABEL] = SAMPLE_INDEX_AXIS
                if group.axis is None:
                    options = {"— choose axis —": _NO_AXIS, **options}
                self.axis.options = options
                self.axis.value = _NO_AXIS if group.axis is None else group.axis
                self.start.end = max(info.number_of_rows - 1, 0)
                self.count.end = info.number_of_rows
                self.card.title = self._title()
            self.start.value = group.start
            self.count.value = group.count or 0
            self.mode.value = group.mode
        finally:
            app._syncing = False
        est = group.estimate
        if est is None:
            self.estimate.object = "" if info is None else "Choose an axis to see the memory estimate."
        else:
            store = app.controller.store
            fits = est.peak_bytes <= store.budget_bytes - store.pinned_bytes
            text = (
                f"**Estimate:** {format_bytes(est.resident_bytes)} retained + "
                f"{format_bytes(est.transient_bytes)} transient peak"
                f"{'' if est.exact else ' (approximate: unknown types)'} — "
                f"{'fits' if fits else '**exceeds**'} the free budget "
                f"({format_bytes(max(store.budget_bytes - store.pinned_bytes, 0))})"
            )
            if est.problems:
                text += "\n\n⚠️ " + " ".join(est.problems)
            self.estimate.object = text
        busy = group.busy is not None
        self.add_all_button.disabled = len(group.channels) >= _ADD_ALL_LIMIT or not any(
            name not in group.channels for name in self._addable_channels()
        )
        self.clear_channels_button.disabled = not group.channels
        self.load_button.disabled = busy or info is None or est is None or bool(est.problems)
        self.cancel_button.disabled = not busy
        self.unload_button.disabled = busy or group.dataset is None
        status = []
        if group.busy:
            progress = f" ({group.progress[0]}/{group.progress[1]} channels)" if group.progress else ""
            status.append(f"⏳ {group.busy}{progress}")
        if group.error:
            status.append(f"❌ {group.error}")
        if group.dataset is not None:
            ds = group.dataset
            status.append(
                f"Loaded {len(ds.frame):,} rows × {len(ds.frame.columns)} channels ({format_bytes(ds.nbytes)})"
            )
            if not ds.reusable:
                status.append("**Snapshot — refreshed data has not been loaded.**")
        self.status.object = "\n\n".join(status)
        self.status.visible = bool(status)
        self._render_plot()

    def _render_plot(self) -> None:
        dataset = self.group.dataset
        key = None if dataset is None else (dataset.key, self.group.mode)
        if key == self._plot_key:
            return
        self._plot_key = key
        self.plot.object = None
        if dataset is None:
            self.notices.object = ""
            self.notices.visible = False
            return
        request = dataset.request
        result = build_plot(
            dataset,
            self.group.mode,
            title=f"{self.group.node.name} (rows {request.start}–{request.start + request.count - 1})",
        )
        self.notices.object = "\n\n".join(f"ℹ️ {n}" for n in result.notices)
        self.notices.visible = bool(result.notices)
        self.plot.object = result.plot

    def dispose(self) -> None:
        self.plot.object = None
        self._plot_key = None


def create_app(
    *,
    connector: Connector | None = None,
    workspace_path: Path | None = None,
    budget_bytes: int = 3_000_000_000,
    page_size: int = 200,
    query_batch_size: int = 2000,
    cache_budget_bytes: int = 64 * 1024 * 1024,
    controller: WorkbenchController | None = None,
) -> OdsblickApp:
    """Create a fresh, session-local odsblick application (Panel server session or Jupyter cell)."""
    pn.extension("tabulator", notifications=True)
    holder: dict[str, OdsblickApp] = {}

    def post(callback: Callable[[], None]) -> None:
        holder["app"].post(callback)

    if controller is None:
        controller = WorkbenchController(
            runner=ThreadRunner(post),
            connector=connector,
            workspace=WorkspaceStore(workspace_path),
            budget_bytes=budget_bytes,
            page_size=page_size,
            query_batch_size=query_batch_size,
            cache_budget_bytes=cache_budget_bytes,
        )
    app = OdsblickApp(controller)
    holder["app"] = app
    app.attach_session()
    return app
