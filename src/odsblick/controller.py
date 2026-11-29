"""Panel-independent application state and workflow commands for odsblick."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from .connections import Config, connect
from .data import (
    SAMPLE_INDEX_AXIS,
    BudgetExceededError,
    BulkConnection,
    Dataset,
    DataStore,
    Estimate,
    LoadCancelledError,
    LoadError,
    LoadRequest,
    SubmatrixInfo,
    estimate,
    format_bytes,
    load_cached,
    read_submatrix_info,
)
from .hierarchy import HierarchyBrowser, NodeRef, Window
from .plotting import PlotMode, compute_stats
from .workspace import (
    PLOT_MODES,
    BranchSettings,
    GroupSettings,
    SavedNode,
    WorkspaceError,
    WorkspaceState,
    WorkspaceStore,
    node_id,
)

_log = logging.getLogger(__name__)
T = TypeVar("T")
MAX_NOTICES = 30
PREVIEW_LIMIT = 100_000


class Connection(BulkConnection, Protocol):
    def close(self) -> None: ...


Connector = Callable[[Config, str | None], Connection]


@dataclass(frozen=True, slots=True)
class Outcome:
    value: Any = None
    error: BaseException | None = None


class Runner(Protocol):
    """Executes ODS jobs one at a time and delivers results on the UI thread."""

    def submit(self, job: Callable[[], Any], done: Callable[[Outcome], None]) -> None: ...

    def post(self, callback: Callable[[], None]) -> None: ...

    def shutdown(self) -> None: ...


class ImmediateRunner:
    """Runs jobs synchronously; used in tests and scripts."""

    def submit(self, job: Callable[[], Any], done: Callable[[Outcome], None]) -> None:
        done(_run(job))

    def post(self, callback: Callable[[], None]) -> None:
        callback()

    def shutdown(self) -> None:
        pass


class ThreadRunner:
    """Serializes jobs on one worker thread (ConI is not assumed to be thread-safe)."""

    def __init__(self, post: Callable[[Callable[[], None]], None]) -> None:
        self._post = post
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="odsblick-ods")

    def submit(self, job: Callable[[], Any], done: Callable[[Outcome], None]) -> None:
        def work() -> None:
            outcome = _run(job)
            self._post(lambda: done(outcome))

        self._executor.submit(work)

    def post(self, callback: Callable[[], None]) -> None:
        self._post(callback)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)


def _run(job: Callable[[], Any]) -> Outcome:
    try:
        return Outcome(job())
    except Exception as exc:  # delivered to the UI as an explicit error
        _log.debug("job failed", exc_info=True)
        return Outcome(error=exc)


@dataclass(frozen=True, slots=True)
class Notice:
    level: Literal["info", "warning", "error"]
    text: str


@dataclass
class BranchView:
    path: tuple[NodeRef, ...]
    filter_text: str = ""
    offset: int = 0
    window: Window | None = None
    loading: bool = False
    error: str | None = None
    generation: int = 0

    @property
    def node(self) -> NodeRef | None:
        return self.path[-1] if self.path else None

    @property
    def id(self) -> str:
        return node_id(None if not self.path else self.path[-1].key)


@dataclass
class Group:
    node: NodeRef
    info: SubmatrixInfo | None = None
    channels: tuple[str, ...] = ()
    axis: str | None = None
    start: int = 0
    count: int | None = None
    mode: PlotMode = "normalized"
    estimate: Estimate | None = None
    dataset: Dataset | None = None
    busy: str | None = None
    error: str | None = None
    progress: tuple[int, int] | None = None
    generation: int = 0
    cancel_event: threading.Event | None = None
    notices: tuple[str, ...] = ()
    path: tuple[NodeRef, ...] = ()
    info_generation: int = -1

    @property
    def id(self) -> str:
        return node_id(self.node.key)

    def request(self) -> LoadRequest | None:
        if self.info is None or self.axis is None:
            return None
        count = self.info.number_of_rows - self.start if self.count is None else self.count
        return LoadRequest(self.node.iid, self.channels, self.axis, self.start, count)


@dataclass(frozen=True, slots=True)
class TreeRow:
    kind: Literal["node", "more", "loading", "error", "empty"]
    branch_id: str
    depth: int
    text: str
    path: tuple[NodeRef, ...] = ()
    expandable: bool = False
    expanded: bool = False
    selectable: bool = False
    selected: bool = False

    @property
    def node(self) -> NodeRef | None:
        return self.path[-1] if self.path else None


@dataclass
class Preview:
    enabled: bool = False
    path: tuple[NodeRef, ...] = ()
    visible: bool = False
    busy: bool = False
    dataset: Dataset | None = None
    error: str | None = None
    message: str = ""
    generation: int = 0
    cancel_event: threading.Event | None = None


@dataclass
class _RestorePlan:
    branches: list[tuple[tuple[NodeRef, ...], Window, BranchSettings]] = field(default_factory=list)
    groups: list[tuple[NodeRef, SubmatrixInfo, GroupSettings | None, tuple[NodeRef, ...]]] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


Listener = Callable[[str], None]


class WorkbenchController:
    """Owns the connection, browser, selection, loaded data and workspace state of one app session.

    All commands are called on the UI thread; ODS work runs through ``runner``. Results of operations
    that were superseded (new connection, collapsed branch, removed group) are discarded.
    """

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        connector: Connector | None = None,
        workspace: WorkspaceStore | None = None,
        budget_bytes: int = 3_000_000_000,
        page_size: int = 200,
        query_batch_size: int = 2000,
        cache_budget_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.runner: Runner = runner or ImmediateRunner()
        self._connector: Connector = connector or (lambda config, secret: connect(config, secret))
        self.workspace = workspace
        self.store = DataStore(budget_bytes)
        self.page_size = page_size
        self.query_batch_size = query_batch_size
        self.cache_budget_bytes = cache_budget_bytes

        self.status: Literal["disconnected", "connecting", "connected"] = "disconnected"
        self.status_text = "Not connected"
        self.profile: Config | None = None
        self.con_i: Connection | None = None
        self.browser: HierarchyBrowser | None = None
        self.branches: dict[str, BranchView] = {}
        self.focus: str = ""
        self.groups: OrderedDict[str, Group] = OrderedDict()
        self.notices: list[Notice] = []
        self.inspection: tuple[NodeRef, dict[str, Any]] | None = None
        self.preview = Preview()
        self.workspace_error: str | None = None
        self._saved: WorkspaceState | None = None
        self._dirty = False
        self._generation = 0
        self._listeners: list[Listener] = []
        self._closed = False
        self._load_workspace()

    # ------------------------------------------------------------------ observation
    def subscribe(self, listener: Listener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def _changed(self, topic: str) -> None:
        if topic not in ("notices", "inspection", "preview"):
            self._dirty = True
        for listener in list(self._listeners):
            listener(topic)

    def notify(self, level: Literal["info", "warning", "error"], text: str) -> None:
        self.notices.append(Notice(level, text))
        del self.notices[:-MAX_NOTICES]
        self._changed("notices")

    @property
    def connected(self) -> bool:
        return self.status == "connected"

    @property
    def context_key(self) -> str | None:
        return None if self.profile is None else self.profile.context_key

    @property
    def data_context(self) -> str:
        return f"{self.context_key}:{self._generation}:{self.store.generation}"

    # ------------------------------------------------------------------ connection
    def set_profile(self, profile: Config) -> None:
        if self.status != "disconnected":
            raise RuntimeError("Disconnect before changing the connection profile")
        self.profile = profile
        self._changed("connection")

    def connect(self, secret: str | None = None) -> None:
        if self.profile is None:
            self.notify("error", "Configure a connection profile first.")
            return
        if self.status != "disconnected":
            return
        profile = self.profile
        self._generation += 1
        generation = self._generation
        self.status, self.status_text = "connecting", f"Connecting to {profile.url} …"
        self._changed("connection")
        saved = self._saved if self._saved is not None and self._saved.context_key == profile.context_key else None

        def job() -> tuple[Connection, HierarchyBrowser, Window, _RestorePlan]:
            con_i = self._connector(profile, secret or None)
            try:
                browser = HierarchyBrowser(
                    con_i,
                    page_size=self.page_size,
                    query_batch_size=self.query_batch_size,
                    cache_budget_bytes=self.cache_budget_bytes,
                )
                root_settings = saved.branches.get("", BranchSettings()) if saved else BranchSettings()
                root = _window(browser, None, root_settings)
                plan = _plan_restore(browser, con_i, saved) if saved else _RestorePlan()
            except BaseException:
                con_i.close()
                raise
            return con_i, browser, root, plan

        def done(outcome: Outcome) -> None:
            if generation != self._generation:
                if outcome.value is not None:
                    stale_con = outcome.value[0]
                    self.runner.submit(stale_con.close, lambda _: None)
                return
            if outcome.error is not None:
                self.status, self.status_text = "disconnected", "Connection failed"
                self._changed("connection")
                self.notify("error", f"Connection failed: {outcome.error}")
                return
            con_i, browser, root, plan = outcome.value
            self.con_i, self.browser = con_i, browser
            self.status, self.status_text = "connected", f"Connected to {profile.name} ({profile.url})"
            self.branches = {"": BranchView((), root.filter_text, root.offset, root)}
            self.focus = ""
            self._apply_restore(plan)
            self._changed("connection")
            self._changed("tree")
            self._changed("groups")

        self.runner.submit(job, done)

    def disconnect(self) -> None:
        if self.status == "disconnected":
            return
        if self.status == "connected":
            self._saved = self.snapshot()
        self._generation += 1
        for group in self.groups.values():
            if group.cancel_event is not None:
                group.cancel_event.set()
        self.close_preview()
        self.preview.path = ()
        con_i = self.con_i
        self.con_i, self.browser = None, None
        self.branches.clear()
        self.groups.clear()
        self.store.clear()
        self.inspection = None
        self.status, self.status_text = "disconnected", "Not connected"
        if con_i is not None:
            self.runner.submit(con_i.close, lambda outcome: None)
        self._changed("connection")
        self._changed("tree")
        self._changed("groups")

    # ------------------------------------------------------------------ hierarchy
    def is_expandable(self, node: NodeRef) -> bool:
        return self.browser is not None and self.browser.has_child_relation(node)

    def expand(self, path: tuple[NodeRef, ...]) -> None:
        if self.browser is None or not path or not self.is_expandable(path[-1]):
            return
        branch_id = node_id(path[-1].key)
        if branch_id not in self.branches:
            self.branches[branch_id] = BranchView(path)
        self.focus = branch_id
        self._load_branch(branch_id)

    def collapse(self, path: tuple[NodeRef, ...]) -> None:
        if not path:
            return
        for branch_id, view in list(self.branches.items()):
            if view.path[: len(path)] == path:
                del self.branches[branch_id]
        if self.focus not in self.branches:
            self.focus = node_id(path[-2].key) if len(path) > 1 else ""
        self._changed("tree")

    def toggle(self, path: tuple[NodeRef, ...]) -> None:
        if path and node_id(path[-1].key) in self.branches:
            self.collapse(path)
        else:
            self.expand(path)

    def set_focus(self, branch_id: str) -> None:
        if branch_id in self.branches:
            self.focus = branch_id
            self._changed("tree")

    def set_filter(self, branch_id: str, filter_text: str) -> None:
        view = self.branches.get(branch_id)
        if view is None or view.filter_text == filter_text:
            return
        view.filter_text, view.offset = filter_text, 0
        self._load_branch(branch_id)

    def page(self, branch_id: str, delta: int) -> None:
        view = self.branches.get(branch_id)
        if view is None or view.window is None:
            return
        limit = view.window.limit
        last_offset = max((view.window.matching - 1) // limit * limit, 0)
        offset = min(max(view.offset + delta * limit, 0), last_offset)
        if offset != view.offset:
            view.offset = offset
            self._load_branch(branch_id)

    def refresh(self, branch_id: str) -> None:
        view = self.branches.get(branch_id)
        browser = self.browser
        if view is None or browser is None:
            return
        self.store.invalidate()
        for group in self.groups.values():
            group.generation += 1
            if group.cancel_event is not None:
                group.cancel_event.set()
            group.busy, group.progress, group.cancel_event = None, None, None
        self._stop_preview()
        if self.preview.visible and self.preview.dataset is None:
            self.preview.message = "Refresh cancelled the preview. Use Preview selected to reload."
        self._changed("groups")
        self._changed("preview")
        node = view.node

        def invalidate() -> None:
            browser.invalidate(node)

        def invalidated(outcome: Outcome) -> None:
            if outcome.error is not None:
                self.notify("error", f"Refresh failed: {outcome.error}")

        self.runner.submit(invalidate, invalidated)
        self._load_branch(branch_id)

    def _load_branch(self, branch_id: str) -> None:
        view, browser = self.branches[branch_id], self.browser
        if browser is None:
            return
        view.generation += 1
        view.loading, view.error = True, None
        generation, connection = view.generation, self._generation
        settings = BranchSettings(view.filter_text, view.offset)
        node = view.node
        self._changed("tree")

        def done(outcome: Outcome) -> None:
            if connection != self._generation or self.branches.get(branch_id) is not view:
                return
            if view.generation != generation:
                return
            view.loading = False
            if outcome.error is not None:
                view.error = str(outcome.error)
                self.notify("error", f"Loading children failed: {outcome.error}")
            else:
                view.window = outcome.value
                view.offset = view.window.offset
            self._changed("tree")

        self.runner.submit(lambda: _window(browser, node, settings), done)

    def tree_rows(self) -> list[TreeRow]:
        rows: list[TreeRow] = []
        root = self.branches.get("")
        if root is not None:
            self._branch_rows(root, 0, rows)
        return rows

    def _branch_rows(self, view: BranchView, depth: int, rows: list[TreeRow]) -> None:
        window = view.window
        if view.error is not None:
            rows.append(TreeRow("error", view.id, depth, f"⚠ {view.error}", view.path))
        if window is None:
            if view.loading:
                rows.append(TreeRow("loading", view.id, depth, "Loading …", view.path))
            return
        if not window.items:
            text = "no children" if not window.filter_text else f"no match for '{window.filter_text}'"
            rows.append(TreeRow("empty", view.id, depth, text, view.path))
        for node in window.items:
            path = (*view.path, node)
            child_id = node_id(node.key)
            expanded = child_id in self.branches
            rows.append(
                TreeRow(
                    "node",
                    view.id,
                    depth,
                    node.name or f"<{node.entity} {node.iid}>",
                    path,
                    expandable=self.is_expandable(node),
                    expanded=expanded,
                    selectable=node.is_submatrix,
                    selected=child_id in self.groups,
                )
            )
            if expanded:
                self._branch_rows(self.branches[child_id], depth + 1, rows)
        if window.has_more or window.has_previous:
            first, last = window.offset + 1, window.offset + len(window.items)
            text = f"… showing {first}–{last} of {window.matching}"
            if window.matching != window.total:
                text += f" matches ({window.total} total)"
            rows.append(TreeRow("more", view.id, depth, text + " — search or page", view.path))
        elif view.loading:
            rows.append(TreeRow("loading", view.id, depth, "Loading …", view.path))

    def inspect(self, node: NodeRef) -> None:
        browser = self.browser
        if browser is None:
            return
        connection = self._generation

        def done(outcome: Outcome) -> None:
            if connection != self._generation:
                return
            if outcome.error is not None:
                self.notify("error", f"Reading details of '{node.name}' failed: {outcome.error}")
                return
            self.inspection = (node, outcome.value)
            self._changed("inspection")

        self.runner.submit(lambda: browser.instance_info(node), done)

    # ------------------------------------------------------------------ selection and data
    def select(
        self, node: NodeRef, settings: GroupSettings | None = None, *, path: tuple[NodeRef, ...] | None = None
    ) -> None:
        if self.con_i is None or not node.is_submatrix:
            if not node.is_submatrix:
                self.notify("warning", f"Only submatrices can be selected; '{node.name}' is a {node.base_name}.")
            return
        group_id = node_id(node.key)
        if group_id in self.groups:
            return
        if path is not None and (not path or path[-1].key != node.key):
            raise ValueError("Selection path must end at the selected submatrix")
        if path is None:
            path = next((row.path for row in self.tree_rows() if row.node and row.node.key == node.key), ())
        group = Group(node, busy="Reading channels …", path=path)
        self.groups[group_id] = group
        con_i, connection, cache_generation = self.con_i, self._generation, self.store.generation
        self._changed("groups")
        self._changed("tree")

        def done(outcome: Outcome) -> None:
            if connection != self._generation or self.groups.get(group_id) is not group:
                return
            group.busy = None
            if outcome.error is not None:
                group.error = f"Reading channels failed: {outcome.error}"
            else:
                self._init_group(group, outcome.value, settings, generation=cache_generation)
            self._changed("groups")

        self.runner.submit(lambda: read_submatrix_info(con_i, node.iid), done)

    def _init_group(
        self, group: Group, info: SubmatrixInfo, settings: GroupSettings | None, *, generation: int | None = None
    ) -> None:
        group.info = info
        group.info_generation = self.store.generation if generation is None else generation
        group.axis = info.default_axis()
        if settings is not None:
            missing = [c for c in settings.channels if c not in info.plottable_names]
            group.channels = tuple(c for c in settings.channels if c in info.plottable_names)
            if settings.axis is not None and (settings.axis in info.independent_names or settings.axis == ""):
                group.axis = settings.axis
            elif settings.axis is not None:
                missing.append(settings.axis)
            group.start = min(settings.start, max(info.number_of_rows - 1, 0))
            if settings.count is not None:
                group.count = max(min(settings.count, info.number_of_rows - group.start), 1)
            group.mode = settings.mode if settings.mode in PLOT_MODES else "normalized"  # type: ignore[assignment]
            if missing:
                self.notify("warning", f"'{info.name}': saved channels no longer exist: {', '.join(missing)}")
        self._update_estimate(group)

    def deselect(self, group_id: str) -> None:
        group = self.groups.pop(group_id, None)
        if group is None:
            return
        if group.cancel_event is not None:
            group.cancel_event.set()
        self._release(group)
        self._changed("groups")
        self._changed("tree")

    def toggle_selection(self, node: NodeRef, *, path: tuple[NodeRef, ...] | None = None) -> None:
        if node_id(node.key) in self.groups:
            self.deselect(node_id(node.key))
        else:
            self.select(node, path=path)

    def update_group(
        self,
        group_id: str,
        *,
        channels: tuple[str, ...] | None = None,
        axis: str | None = None,
        start: int | None = None,
        count: int | None = None,
        mode: PlotMode | None = None,
    ) -> None:
        group = self.groups.get(group_id)
        if group is None:
            return
        if channels is not None:
            group.channels = tuple(dict.fromkeys(channels))
        if axis is not None:
            group.axis = axis
        if start is not None:
            group.start = max(start, 0)
        if count is not None:
            group.count = count if count > 0 else None
        if mode is not None:
            group.mode = mode
        self._update_estimate(group)
        self._changed("group:" + group_id)

    def _update_estimate(self, group: Group) -> None:
        request = group.request()
        group.estimate = None if request is None or group.info is None else estimate(group.info, request)

    def load_group(self, group_id: str) -> None:
        group = self.groups.get(group_id)
        if group is None or group.info is None or self.con_i is None or group.busy is not None:
            return
        request = group.request()
        if request is None:
            group.error = "Choose an axis (the submatrix has no unique independent channel)."
            self._changed("group:" + group_id)
            return
        est = estimate(group.info, request)
        group.estimate = est
        if est.problems:
            group.error = " ".join(est.problems)
            self._changed("group:" + group_id)
            return
        if (
            group.dataset is not None
            and group.dataset.reusable
            and group.dataset.key[:6] == request.key(self.data_context)
        ):
            return
        group.generation += 1
        generation, connection = group.generation, self._generation
        cancel = threading.Event()
        group.cancel_event, group.busy, group.error, group.progress = cancel, "Loading …", None, (0, 0)
        con_i, info, context = self.con_i, group.info, self.data_context
        cache_generation = self.store.generation
        fresh_metadata = group.info_generation != cache_generation
        all_remaining = group.count is None
        self._changed("group:" + group_id)

        def report(done_count: int, total: int) -> None:
            def apply() -> None:
                if self.groups.get(group_id) is group and group.generation == generation and group.busy:
                    group.progress = (done_count, total)
                    self._changed("group:" + group_id)

            self.runner.post(apply)

        def job() -> tuple[SubmatrixInfo, Dataset]:
            if cancel.is_set():
                raise LoadCancelledError("Load cancelled")
            current_info = read_submatrix_info(con_i, info.submatrix_id) if fresh_metadata else info
            current_request = (
                LoadRequest(
                    request.submatrix_id,
                    request.channels,
                    request.axis,
                    request.start,
                    current_info.number_of_rows - request.start,
                )
                if fresh_metadata and all_remaining
                else request
            )
            dataset = self._load_dataset(
                con_i, current_info, current_request, context, cache_generation, cancel, report
            )
            return current_info, dataset

        def done(outcome: Outcome) -> None:
            if connection != self._generation or self.groups.get(group_id) is not group:
                if outcome.error is None:
                    self.store.unpin(outcome.value[1].key)
                return
            if group.generation != generation:
                if outcome.error is None:
                    self.store.unpin(outcome.value[1].key)
                return
            group.busy, group.progress, group.cancel_event = None, None, None
            if isinstance(outcome.error, LoadCancelledError):
                self.notify("info", f"Loading '{group.node.name}' cancelled.")
            elif isinstance(outcome.error, BudgetExceededError):
                group.error = str(outcome.error)
                self.notify("warning", f"'{group.node.name}': {group.error}")
            elif outcome.error is not None:
                group.error = f"Load failed: {outcome.error}"
                self.notify("error", f"'{group.node.name}': {group.error}")
            else:
                current_info, dataset = outcome.value
                group.info, group.info_generation = current_info, cache_generation
                self._update_estimate(group)
                self._attach(group, dataset)
            self._changed("group:" + group_id)

        self.runner.submit(job, done)

    def _attach(self, group: Group, dataset: Dataset) -> None:
        previous = group.dataset
        group.dataset, group.error = dataset, None
        if previous is not None:
            self.store.unpin(previous.key)

    def cancel_load(self, group_id: str) -> None:
        group = self.groups.get(group_id)
        if group is not None and group.cancel_event is not None:
            group.cancel_event.set()

    def unload_group(self, group_id: str) -> None:
        group = self.groups.get(group_id)
        if group is None:
            return
        self._release(group)
        self._changed("group:" + group_id)

    def _release(self, group: Group) -> None:
        if group.dataset is not None:
            self.store.unpin(group.dataset.key)
            group.dataset = None

    def memory_text(self) -> str:
        used, pinned = self.store.resident_bytes, self.store.pinned_bytes
        return (
            f"{format_bytes(used)} of {format_bytes(self.store.budget_bytes)} used "
            f"({format_bytes(pinned)} displayed/pending, {format_bytes(used - pinned)} cached)"
        )

    def _load_dataset(
        self,
        con_i: Connection,
        info: SubmatrixInfo,
        request: LoadRequest,
        context: str,
        generation: int,
        cancel: threading.Event,
        progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> Dataset:
        dataset = load_cached(
            self.store,
            con_i,
            info,
            request,
            context=context,
            generation=generation,
            cancelled=cancel.is_set,
            progress=progress,
        )
        try:
            if "channels" not in dataset.stats:
                dataset.stats["channels"] = compute_stats(dataset.frame, request.channels)
            if cancel.is_set():
                raise LoadCancelledError("Load cancelled")
        except Exception:
            self.store.unpin(dataset.key)
            raise
        return dataset

    # ------------------------------------------------------------------ local-column preview
    def focus_preview(self, path: tuple[NodeRef, ...]) -> None:
        preview = self.preview
        if not path or path[-1].base_name.casefold() != "aolocalcolumn":
            path = ()
        if preview.path == path:
            return
        self._stop_preview(clear=True)
        preview.path = path
        self._changed("preview")
        if preview.enabled and path:
            self.request_preview()

    def set_preview_enabled(self, enabled: bool) -> None:
        self.preview.enabled = enabled
        if enabled:
            self.request_preview()
        else:
            self._stop_preview(clear=True)
            self._changed("preview")

    def _stop_preview(self, *, clear: bool = False) -> None:
        preview = self.preview
        preview.generation += 1
        if preview.cancel_event is not None:
            preview.cancel_event.set()
        preview.cancel_event, preview.busy = None, False
        if clear:
            if preview.dataset is not None:
                self.store.unpin(preview.dataset.key)
            preview.dataset, preview.error, preview.message = None, None, ""
            preview.visible = False

    def close_preview(self) -> None:
        self.preview.enabled = False
        self._stop_preview(clear=True)
        self._changed("preview")

    def request_preview(self) -> None:
        preview, con_i = self.preview, self.con_i
        path = preview.path
        if con_i is None or not path:
            self._changed("preview")
            return
        if preview.busy or (preview.dataset is not None and preview.dataset.reusable):
            return
        self._stop_preview(clear=True)
        preview.visible, preview.busy = True, True
        cancel = threading.Event()
        preview.cancel_event = cancel
        generation, connection = preview.generation, self._generation
        cache_generation, context = self.store.generation, self.data_context
        self._changed("preview")

        def job() -> Dataset | None:
            if cancel.is_set():
                raise LoadCancelledError("Preview cancelled")
            if len(path) < 2 or not path[-2].is_submatrix:
                raise LoadError("Local column has no submatrix in its tree path")
            info = read_submatrix_info(con_i, path[-2].iid)
            channel = next((c for c in info.channels if c.id == path[-1].iid), None)
            if channel is None:
                raise LoadError("The selected local column no longer exists")
            if not channel.can_preview:
                raise LoadError(f"Preview requires a known numeric type, not {channel.datatype or 'unknown'}")
            if info.number_of_rows == 0:
                return None
            request = LoadRequest(
                info.submatrix_id,
                (channel.name,),
                SAMPLE_INDEX_AXIS,
                0,
                min(info.number_of_rows, PREVIEW_LIMIT),
            )
            return self._load_dataset(con_i, info, request, context, cache_generation, cancel)

        def done(outcome: Outcome) -> None:
            if connection != self._generation or generation != preview.generation:
                if outcome.error is None and outcome.value is not None:
                    self.store.unpin(outcome.value.key)
                return
            preview.busy, preview.cancel_event = False, None
            if isinstance(outcome.error, LoadCancelledError):
                preview.message = "Preview cancelled."
            elif outcome.error is not None:
                preview.error = f"Preview unavailable: {outcome.error}"
                self.notify("warning", preview.error)
            elif outcome.value is None:
                preview.message = "This local column has no values."
            else:
                preview.dataset = outcome.value
            self._changed("preview")

        self.runner.submit(job, done)

    # ------------------------------------------------------------------ workspace
    def _load_workspace(self) -> None:
        if self.workspace is None:
            return
        try:
            self._saved = self.workspace.load()
        except WorkspaceError as exc:
            self.workspace_error = str(exc)
            self.notices.append(Notice("error", f"{exc}. Saving is disabled until the workspace is reset."))
            return
        if self._saved is not None:
            self.profile = self._saved.profile

    def snapshot(self) -> WorkspaceState:
        if self.status != "connected":
            base = self._saved or WorkspaceState()
            return WorkspaceState(
                self.profile,
                self.context_key,
                list(base.expanded),
                dict(base.branches),
                list(base.selected),
                dict(base.groups),
            )
        expanded = [tuple(SavedNode(n.entity, n.iid, n.name) for n in v.path) for v in self.branches.values() if v.path]
        branches = {
            bid: BranchSettings(v.filter_text, v.offset)
            for bid, v in self.branches.items()
            if v.filter_text or v.offset
        }
        selected = [SavedNode(g.node.entity, g.node.iid, g.node.name) for g in self.groups.values()]
        groups = {
            gid: GroupSettings(
                list(g.channels),
                g.axis,
                g.start,
                g.count,
                g.mode,
                [SavedNode(n.entity, n.iid, n.name) for n in g.path],
            )
            for gid, g in self.groups.items()
        }
        return WorkspaceState(self.profile, self.context_key, expanded, branches, selected, groups)

    @property
    def dirty(self) -> bool:
        return self._dirty

    def flush_workspace(self) -> None:
        if self.workspace is None or self.workspace_error is not None or not self._dirty:
            return
        self._dirty = False
        try:
            self.workspace.save(self.snapshot())
        except OSError as exc:
            self._dirty = True
            self.notify("error", f"Saving the workspace failed: {exc}")

    def reset_workspace(self) -> None:
        if self.workspace is None:
            return
        try:
            self.workspace.reset()
        except OSError as exc:
            self.notify("error", f"Resetting the workspace failed: {exc}")
            return
        self.workspace_error = None
        self._saved = None
        self._dirty = False
        self.notify("info", "Workspace reset.")

    def _apply_restore(self, plan: _RestorePlan) -> None:
        for path, window, settings in plan.branches:
            view = BranchView(path, settings.filter_text, window.offset, window)
            self.branches[view.id] = view
        for text in plan.missing:
            self.notify("warning", f"Saved item no longer available: {text}")
        for node, info, group_settings, path in plan.groups:
            group = Group(node, path=path)
            self.groups[group.id] = group
            self._init_group(group, info, group_settings)

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        if self._closed:
            return
        self.flush_workspace()
        self.disconnect()
        self._dirty = False
        self._closed = True
        self._listeners.clear()
        self.runner.shutdown()


def _window(browser: HierarchyBrowser, node: NodeRef | None, settings: BranchSettings) -> Window:
    def fetch(offset: int) -> Window:
        if node is None:
            return browser.roots(settings.filter_text, offset)
        return browser.children(node, settings.filter_text, offset)

    window = fetch(settings.offset)
    if window.offset and window.offset >= window.matching:
        window = fetch(max((window.matching - 1) // window.limit * window.limit, 0))
    return window


def _plan_restore(browser: HierarchyBrowser, con_i: BulkConnection, saved: WorkspaceState) -> _RestorePlan:
    """Revalidate saved paths/selection against the server, querying only the saved branches."""
    plan = _RestorePlan()
    restored: set[tuple[str, int]] = set()
    for saved_path in sorted(saved.expanded, key=len):
        parent: NodeRef | None = None
        resolved: list[NodeRef] = []
        for saved_node in saved_path:
            if parent is not None and parent.key not in restored:
                break  # an ancestor was not restorable
            child = browser.find_child(parent, saved_node.key)
            if child is None:
                plan.missing.append(" / ".join(n.name for n in saved_path))
                break
            resolved.append(child)
            parent = child
        else:
            if resolved and browser.has_child_relation(resolved[-1]):
                settings = saved.branches.get(node_id(resolved[-1].key), BranchSettings())
                plan.branches.append((tuple(resolved), _window(browser, resolved[-1], settings), settings))
                restored.add(resolved[-1].key)
    for saved_node in saved.selected:
        node = browser.lookup(saved_node.entity, saved_node.iid)
        if node is None or not node.is_submatrix:
            plan.missing.append(saved_node.name)
            continue
        group_settings = saved.groups.get(node_id(node.key))
        path: tuple[NodeRef, ...] = ()
        if group_settings and group_settings.path and group_settings.path[-1].key == node.key:
            resolved_path: list[NodeRef] = []
            parent = None
            for saved_part in group_settings.path:
                child = browser.find_child(parent, saved_part.key)
                if child is None:
                    break
                resolved_path.append(child)
                parent = child
            else:
                path = tuple(resolved_path)
        elif not group_settings or not group_settings.path:
            for branch_path, _, _ in plan.branches:
                if branch_path[-1].key == node.key:
                    path = branch_path
                    break
                relation = browser.child_relation(branch_path[-1].entity)
                if relation is not None and relation.entity_name == node.entity:
                    child = browser.find_child(branch_path[-1], node.key)
                    if child is not None:
                        path = (*branch_path, child)
                        break
        info = read_submatrix_info(con_i, node.iid)
        plan.groups.append((node, info, group_settings, path))
    return plan
