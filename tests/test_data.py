from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import Channel, FakeOds

from odsblick.data import (
    SAMPLE_INDEX_AXIS,
    BudgetExceededError,
    Dataset,
    DataStore,
    Estimate,
    LoadCancelledError,
    LoadError,
    LoadRequest,
    estimate,
    load,
    load_cached,
    read_submatrix_info,
)


def test_reads_metadata_without_bulk_values(fake_ods: FakeOds) -> None:
    info = read_submatrix_info(fake_ods, 200)
    assert (info.name, info.number_of_rows, info.default_axis()) == ("Profile_1", 1000, "Time")
    assert info.plottable_names == ("U_q", "Torque")
    assert info.channel("U_q").unit == "V"
    assert fake_ods.bulk_calls == []
    assert all("values" not in str(q.get("$attributes")) for q in fake_ods.queries)


def test_loads_window_channel_by_channel(fake_ods: FakeOds) -> None:
    info = read_submatrix_info(fake_ods, 200)
    request = LoadRequest(200, ("U_q", "Torque"), "Time", 100, 50)
    dataset = load(fake_ods, info, request, context="ctx")
    assert [c["patterns"] for c in fake_ods.bulk_calls] == [["Time"], ["U_q"], ["Torque"]]
    assert all(c["start"] == 100 and c["limit"] == 50 for c in fake_ods.bulk_calls)
    expected_t = np.arange(100, 150) * 0.5
    np.testing.assert_array_equal(dataset.frame.index.to_numpy(), expected_t)
    np.testing.assert_array_equal(
        dataset.frame["U_q"].to_numpy(), np.sin(expected_t)
    )  # external: server ignored window
    assert dataset.frame.index.name == "Time" and dataset.axis_label == "Time [s]"
    frame_bytes = int(dataset.frame.memory_usage(index=True, deep=True).sum())
    assert dataset.nbytes == frame_bytes + 50 * 8 * 2  # plus reserved normalized working copy
    assert dataset.key == ("ctx", 200, ("U_q", "Torque"), "Time", 100, 50)


def test_sample_index_axis_is_labeled_explicitly(fake_ods: FakeOds) -> None:
    info = read_submatrix_info(fake_ods, 200)
    dataset = load(fake_ods, info, LoadRequest(200, ("U_q",), SAMPLE_INDEX_AXIS, 10, 5), context="")
    assert list(dataset.frame.index) == [10, 11, 12, 13, 14]
    assert dataset.axis_label == "Sample index"
    assert [c["patterns"] for c in fake_ods.bulk_calls] == [["U_q"]]


def test_inconsistent_server_lengths_fail(fake_ods: FakeOds) -> None:
    fake_ods.channels[200][1].values = fake_ods.channels[200][1].values[:700]
    info = read_submatrix_info(fake_ods, 200)
    with pytest.raises(LoadError, match="returned 700 values"):
        load(fake_ods, info, LoadRequest(200, ("U_q",), "Time", 0, 10), context="")


def test_load_can_be_cancelled_between_channels(fake_ods: FakeOds) -> None:
    info = read_submatrix_info(fake_ods, 200)
    calls: list[int] = []
    with pytest.raises(LoadCancelledError):
        load(
            fake_ods,
            info,
            LoadRequest(200, ("U_q", "Torque"), "Time", 0, 10),
            context="",
            progress=lambda done, total: calls.append(done),
            cancelled=lambda: len(calls) >= 1,
        )
    assert len(fake_ods.bulk_calls) == 1


def test_validation_and_estimate(fake_ods: FakeOds) -> None:
    fake_ods.add_submatrix(
        300,
        "W",
        100,
        [Channel("T", np.zeros(10), independent=True), Channel("a*", np.zeros(10)), Channel("ab", np.zeros(10))],
    )
    info = read_submatrix_info(fake_ods, 200)
    est = estimate(info, LoadRequest(200, ("U_q", "Label"), "Time", 990, 20))
    assert any("non-numeric" in p for p in est.problems) and any("exceed" in p for p in est.problems)

    ok = estimate(info, LoadRequest(200, ("U_q", "Torque"), "Time", 0, 1000))
    # axis + 2 raw channels + 2 normalized copies, all 8 bytes per row
    assert (ok.resident_bytes, ok.exact, ok.problems) == (1000 * 8 * 5, True, ())
    assert ok.transient_bytes == 1000 * (8 + 40)  # implicit axis expanded as a Python list

    windowed = estimate(info, LoadRequest(200, ("U_q",), "Time", 0, 10))
    assert windowed.transient_bytes == 2 * 1000 * 8  # external column may come back complete

    wildcard = estimate(read_submatrix_info(fake_ods, 300), LoadRequest(300, ("a*",), "T", 0, 10))
    assert any("would also match ab" in p for p in wildcard.problems)


def _dataset(key: str, nbytes: int) -> Dataset:
    return Dataset((key,), LoadRequest(1, ("a",), "", 0, 1), pd.DataFrame(), {}, "", nbytes)


def test_store_budget_pins_and_eviction() -> None:
    store = DataStore(budget_bytes=1000)
    store.add(_dataset("a", 400))
    store.pin(("a",))
    store.add(_dataset("b", 400))
    with pytest.raises(BudgetExceededError, match="Select fewer channels"):
        store.check(Estimate(500, 200, True))
    store.check(Estimate(500, 100, True))  # b is unpinned and can be evicted
    store.make_room(600)
    assert store.get(("b",)) is None and store.get(("a",)) is not None
    with pytest.raises(BudgetExceededError):
        store.add(_dataset("c", 700))
    store.unpin(("a",))
    assert len(store) == 1 and store.resident_bytes == 400 and store.pinned_bytes == 0
    store.make_room(1000)
    assert len(store) == 0


def test_cache_reuses_windows_and_axes_but_reads_missing_channels(fake_ods: FakeOds) -> None:
    store = DataStore()
    info = read_submatrix_info(fake_ods, 200)

    def cached(request: LoadRequest) -> Dataset:
        return load_cached(store, fake_ods, info, request, context="ctx", generation=store.generation)

    request = LoadRequest(200, ("U_q",), "Time", 0, 1000)
    full = cached(request)
    store.unpin(full.key)
    assert cached(request) is full and len(fake_ods.bulk_calls) == 2
    store.unpin(full.key)
    window = cached(LoadRequest(200, ("U_q", "Torque"), "", 10, 20))
    assert [c["patterns"] for c in fake_ods.bulk_calls] == [["Time"], ["U_q"], ["Torque"]]
    np.testing.assert_array_equal(window.frame["U_q"], full.frame["U_q"].iloc[10:30])
    assert not np.shares_memory(window.frame["U_q"].to_numpy(), full.frame["U_q"].to_numpy())
    axis = cached(LoadRequest(200, ("Time",), "", 10, 20))
    np.testing.assert_array_equal(axis.frame["Time"], full.frame.index[10:30])
    assert len(fake_ods.bulk_calls) == 3
    assert axis.axis_label == "Sample index"


def test_cache_lru_refresh_and_pinned_snapshot() -> None:
    store = DataStore(1000)
    a, b = _dataset("a", 400), _dataset("b", 400)
    store.add(a)
    store.add(b)
    assert store.get(a.key) is a
    store.make_room(400)
    assert store.get(b.key) is None and store.get(a.key) is a
    store.pin(a.key)
    generation = store.generation
    store.invalidate()
    assert not a.reusable and store.get(a.key) is None
    assert store.resident_bytes == store.pinned_bytes == 400
    with pytest.raises(LoadCancelledError):
        store.add(_dataset("c", 1), generation=generation)
    store.unpin(a.key)
    assert len(store) == 0


def test_cache_does_not_cross_identity_or_context(fake_ods: FakeOds) -> None:
    store = DataStore()
    info = read_submatrix_info(fake_ods, 200)
    request = LoadRequest(200, ("U_q",), "", 0, 10)
    original = load_cached(store, fake_ods, info, request, context="a", generation=0)
    changed = replace(info, channels=tuple(replace(c, id=c.id + 1) for c in info.channels))
    for metadata, context in ((changed, "a"), (info, "b")):
        dataset = load_cached(store, fake_ods, metadata, request, context=context, generation=0)
        assert dataset is not original
    other = read_submatrix_info(fake_ods, 201)
    load_cached(store, fake_ods, other, replace(request, submatrix_id=201), context="a", generation=0)
    assert len(fake_ods.bulk_calls) == 4


def test_cache_reservations_release_on_error_and_reject_stale_admission(fake_ods: FakeOds) -> None:
    store = DataStore(1000)
    with store.reserve(Estimate(600, 0, True), 0):
        with pytest.raises(BudgetExceededError):
            with store.reserve(Estimate(600, 0, True), 0):
                pytest.fail("overlapping reservations exceeded budget")
    with pytest.raises(RuntimeError):
        with store.reserve(Estimate(900, 0, True), 0):
            raise RuntimeError("test")
    store.check(Estimate(1000, 0, True))
    store.budget_bytes = 1_000_000
    info = read_submatrix_info(fake_ods, 200)
    fake_ods.channels[200][1].values = np.zeros(700)
    with pytest.raises(LoadError, match="returned 700 values"):
        load_cached(
            store,
            fake_ods,
            info,
            LoadRequest(200, ("U_q",), "", 0, 10),
            context="ctx",
            generation=0,
        )
    assert len(store) == 0
