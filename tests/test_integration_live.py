"""Read-only tests against a live ASAM ODS server. Run explicitly with ``pytest -m integration``."""

from __future__ import annotations

from pathlib import Path

import holoviews as hv
import numpy as np
import pytest
from conftest import LIVE_PASSWORD, LIVE_URL, LIVE_USER
from odsbox import ConI

from odsblick.connections import Config, connect
from odsblick.controller import WorkbenchController
from odsblick.data import LoadRequest, estimate, load, read_submatrix_info
from odsblick.hierarchy import HierarchyBrowser, NodeRef
from odsblick.plotting import build_plot, compute_stats
from odsblick.workspace import WorkspaceStore

pytestmark = pytest.mark.integration
MAX_LIVE_ROWS = 1000


def _first_submatrix_path(browser: HierarchyBrowser) -> tuple[NodeRef, ...]:
    """Depth-first search (first few children per level) for a submatrix with rows."""

    def walk(path: tuple[NodeRef, ...]) -> tuple[NodeRef, ...] | None:
        node = path[-1]
        if node.is_submatrix:
            return path
        if not browser.has_child_relation(node):
            return None
        for child in browser.children(node, limit=3).items:
            found = walk((*path, child))
            if found:
                return found
        return None

    for root in browser.roots(limit=3).items:
        found = walk((root,))
        if found:
            return found
    pytest.skip("No submatrix found on the live server")


def test_live_hierarchy_paging_matches_direct_queries(_con_i: ConI) -> None:
    browser = HierarchyBrowser(_con_i, page_size=2, query_batch_size=3)
    path = _first_submatrix_path(browser)
    assert path[0].base_name == "AoTest" and path[-1].is_submatrix
    for parent, child in zip(path, path[1:], strict=False):
        relation = browser.child_relation(parent.entity)
        assert relation is not None and relation.entity_name == child.entity
        direct = _con_i.query({child.entity: {relation.inverse_name: parent.iid}, "$attributes": {"id": 1, "name": 1}})
        window = browser.children(parent)
        assert window.total == len(direct)  # complete despite batch size 3 and page size 2
        assert sorted(direct["id"].astype(int)) == sorted(
            n.iid for offset in range(0, window.total, 2) for n in browser.children(parent, offset=offset).items
        )
        assert browser.children(parent, child.name).items[0].key == child.key

    columns = browser.children(path[-1], limit=1000)
    assert columns.items and all(n.base_name == "AoLocalColumn" for n in columns.items)
    info = browser.instance_info(columns.items[0])
    assert not {"values", "flags", "generation_parameters"} & {k.lower() for k in info}


def test_live_bounded_load_and_plot(_con_i: ConI) -> None:
    browser = HierarchyBrowser(_con_i)
    submatrix = _first_submatrix_path(browser)[-1]
    info = read_submatrix_info(_con_i, submatrix.iid)
    direct_rows = _con_i.query({"AoSubmatrix": {"id": submatrix.iid}, "$attributes": {"number_of_rows": 1}})
    assert info.number_of_rows == int(direct_rows.iloc[0]["number_of_rows"])
    axis = info.default_axis()
    if axis is None or not info.plottable_names or info.number_of_rows < 3:
        pytest.skip(f"Submatrix {submatrix.name} has no unique axis or numeric channel")

    channel = info.plottable_names[0]
    start = min(1, info.number_of_rows - 2)
    count = min(MAX_LIVE_ROWS, info.number_of_rows - start)
    request = LoadRequest(submatrix.iid, (channel,), axis, start, count)
    est = estimate(info, request)
    assert not est.problems and est.resident_bytes > 0

    dataset = load(_con_i, info, request, context="live")
    reference = _con_i.bulk.data_read(
        submatrix.iid, column_patterns=[axis, channel], set_independent_as_index=False, raise_on_partial_result=True
    )
    assert dataset.frame.shape == (count, 1) and dataset.frame.index.name == axis
    np.testing.assert_array_equal(
        dataset.frame[channel].to_numpy(), reference[channel].to_numpy()[start : start + count]
    )
    np.testing.assert_allclose(
        dataset.frame.index.to_numpy(dtype=float), reference[axis].to_numpy(dtype=float)[start : start + count]
    )

    dataset.stats["channels"] = compute_stats(dataset.frame, request.channels)
    for mode in ("normalized", "subplots"):
        result = build_plot(dataset, mode)
        assert result.plot is not None
        hv.render(result.plot)


def test_live_controller_workflow_with_connection_profile(tmp_path: Path) -> None:
    profile = Config("live", LIVE_URL, "basic", username=LIVE_USER)
    controller = WorkbenchController(
        connector=lambda config, secret: connect(config, secret, connection_timeout=30.0, request_timeout=120.0),
        workspace=WorkspaceStore(tmp_path / "ws.json"),
    )
    controller.set_profile(profile)
    controller.connect(LIVE_PASSWORD)
    assert controller.connected, [n.text for n in controller.notices]
    try:
        assert controller.browser is not None
        path = _first_submatrix_path(controller.browser)
        for depth in range(1, len(path)):
            controller.expand(path[:depth])
        assert path[-1].key in {r.node.key for r in controller.tree_rows() if r.node is not None}
        controller.select(path[-1])
        group = next(iter(controller.groups.values()))
        assert group.info is not None and group.error is None
        if group.axis is None or not group.info.plottable_names:
            pytest.skip("Submatrix lacks a unique axis or numeric channel")
        controller.update_group(
            group.id, channels=group.info.plottable_names[:2], count=min(500, group.info.number_of_rows)
        )
        controller.load_group(group.id)
        assert group.dataset is not None, group.error
        assert controller.store.pinned_bytes == group.dataset.nbytes
    finally:
        controller.close()
    assert '"selected"' in (tmp_path / "ws.json").read_text(encoding="utf-8")
