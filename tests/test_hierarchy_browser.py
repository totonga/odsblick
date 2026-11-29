from __future__ import annotations

import pytest
from conftest import FakeOds, build_tree
from odsbox.jaquel import Jaquel

from odsblick.hierarchy import HierarchyBrowser, HierarchyError, NodeRef


def _big_branch(count: int) -> FakeOds:
    fake = build_tree(FakeOds())
    for i in range(count):
        fake.add("TestStep", 10_000 + i, f"Run {i:05d}", 2)
    return fake


def _project_b(browser: HierarchyBrowser) -> NodeRef:
    return next(n for n in browser.roots().items if n.name == "Project B")


def test_traverses_model_relations_to_local_columns(fake_ods: FakeOds) -> None:
    browser = HierarchyBrowser(fake_ods)
    project = browser.roots().items[0]
    step = browser.children(project, "Step 0").items[0]
    measurement = browser.children(step).items[0]
    submatrices = browser.children(measurement)
    assert [n.name for n in submatrices.items] == ["Profile_1", "Profile_2"]
    assert all(n.is_submatrix for n in submatrices.items)
    columns = browser.children(submatrices.items[0])
    assert [n.base_name for n in columns.items] == ["AoLocalColumn"] * 4
    assert not browser.has_child_relation(columns.items[0])
    assert browser.children(columns.items[0]).total == 0


def test_twenty_thousand_children_are_complete_and_searchable() -> None:
    fake = _big_branch(20_000)
    browser = HierarchyBrowser(fake, page_size=150, query_batch_size=3000)
    node = _project_b(browser)
    queries_before = len(fake.queries)
    first = browser.children(node)
    assert (first.total, len(first.items), first.has_more) == (20_000, 150, True)
    assert len(fake.queries) - queries_before == 7  # ceil(20000 / 3000) batches, no 200-row cap

    last = browser.children(node, offset=19_950)
    assert last.items[-1].name == "Run 19999" and not last.has_more
    found = browser.children(node, "1999")
    assert [n.name for n in found.items][:2] == ["Run 01999", "Run 11999"]
    assert found.matching == 12
    assert len(fake.queries) - queries_before == 7  # cached search and paging issue no queries


def test_exact_batch_multiple_issues_final_empty_batch() -> None:
    fake = _big_branch(4000)
    browser = HierarchyBrowser(fake, query_batch_size=2000)
    project_b = _project_b(browser)
    before = len(fake.queries)
    assert browser.children(project_b).total == 4000
    skips = [q["$options"]["$rowskip"] for q in fake.queries[before:]]
    assert skips == [0, 2000, 4000]


def test_failed_listing_is_not_cached(fake_ods: FakeOds) -> None:
    browser = HierarchyBrowser(fake_ods)
    project = browser.roots().items[0]
    fake_ods.fail_entities.add("TestStep")
    with pytest.raises(RuntimeError):
        browser.children(project)
    fake_ods.fail_entities.clear()
    assert browser.children(project).total == 3


def test_repeated_ids_are_rejected(fake_ods: FakeOds) -> None:
    fake_ods.add("TestStep", 10, "duplicate", 1)
    browser = HierarchyBrowser(fake_ods)
    with pytest.raises(HierarchyError, match="repeated id 10"):
        browser.children(browser.roots().items[0])


def test_cache_budget_evicts_lru_and_keeps_selection() -> None:
    fake = _big_branch(500)
    project_a = NodeRef("Project", "AoTest", 1, "Project A")
    project_b = NodeRef("Project", "AoTest", 2, "Project B")
    sizes = {}
    for node in (project_a, project_b):
        probe = HierarchyBrowser(fake)
        probe.children(node)
        sizes[node.name] = probe.cache_bytes
    browser = HierarchyBrowser(fake, cache_budget_bytes=sizes["Project A"] + sizes["Project B"] - 1)
    browser.children(project_b)
    browser.children(project_a)  # evicts the least recently used listing
    assert browser.cache_bytes == sizes["Project A"] <= browser.cache_budget_bytes
    before = len(fake.queries)
    browser.children(project_a)
    assert len(fake.queries) == before
    browser.children(project_b)
    assert len(fake.queries) == before + 1

    submatrix = NodeRef("SubMatrix", "AoSubmatrix", 200, "Profile_1")
    browser.selection.add(submatrix)
    browser.clear_cache()
    assert browser.cache_bytes == 0 and submatrix.key in browser.selection

    before = len(fake.queries)
    tiny = HierarchyBrowser(fake, cache_budget_bytes=100)
    window = tiny.children(project_b, offset=499)
    assert window.items[0].name == "Run 00499" and tiny.cache_bytes == 0  # oversized: served, not cached
    tiny.children(project_b)
    assert len(fake.queries) - before == 2


def test_selection_is_identity_based_and_submatrix_only(fake_ods: FakeOds) -> None:
    browser = HierarchyBrowser(fake_ods)
    sm = NodeRef("SubMatrix", "AoSubmatrix", 200, "Profile_1")
    assert browser.selection.add(sm)
    assert not browser.selection.add(NodeRef("SubMatrix", "AoSubmatrix", 200, "renamed"))
    with pytest.raises(HierarchyError, match="Only submatrices"):
        browser.selection.add(NodeRef("MeaResult", "AoMeasurement", 100, "Measurement"))
    assert browser.selection.items == (sm,)


def test_instance_info_never_requests_bulk_attributes(fake_ods: FakeOds) -> None:
    browser = HierarchyBrowser(fake_ods)
    info = browser.instance_info(NodeRef("LocalColumn", "AoLocalColumn", 200_001, "U_q"))
    query = fake_ods.queries[-1]
    assert query["$attributes"] == {
        "Id": 1,
        "Name": 1,
        "measurement_quantity": {"Id": 1, "Name": 1, "Datatype": 1},
    }
    Jaquel(fake_ods.mc.model(), query)
    assert info["measurement_quantity.Name"] == "U_q"
    assert info["measurement_quantity.Datatype"] == "DT_DOUBLE"
    assert not fake_ods.bulk_calls
    with pytest.raises(HierarchyError, match="no longer exists"):
        browser.instance_info(NodeRef("LocalColumn", "AoLocalColumn", 1, "gone"))
