from __future__ import annotations

import gc
import weakref
from typing import Any

import holoviews as hv
import numpy as np
import pandas as pd
import pytest
from bokeh.models import ColumnDataSource

from odsblick.data import Dataset, LoadRequest
from odsblick.plotting import ChannelStats, build_plot, build_preview_plot, compute_stats, normalize


def _dataset(frame: pd.DataFrame, channels: tuple[str, ...]) -> Dataset:
    request = LoadRequest(1, channels, "Time", 0, len(frame))
    dataset = Dataset(("k",), request, frame, {c: "V" for c in channels}, "Time [s]", 0)
    dataset.stats["channels"] = compute_stats(frame, channels)
    return dataset


def _payload_sizes(plot: Any) -> list[int]:
    figure = hv.render(plot)
    sizes = []
    for source in figure.select({"type": ColumnDataSource}):
        for value in source.data.values():
            sizes.append(
                int(
                    np.asarray(
                        value[0] if isinstance(value, list) and value and hasattr(value[0], "size") else value
                    ).size
                )
            )
    return sizes


def test_normalization_endpoints_constants_and_gaps() -> None:
    values = np.array([-5.0, 0.0, 15.0, np.nan, np.inf])
    stats = compute_stats(pd.DataFrame({"a": values}), ("a",))["a"]
    assert (stats.minimum, stats.maximum, stats.finite_count) == (-5.0, 15.0, 3)
    result = normalize(values, stats)
    assert result is not None
    np.testing.assert_allclose(result[:3], [0.0, 25.0, 100.0])
    assert np.isnan(result[3:]).all()

    constant = normalize(np.array([3.0, np.nan, 3.0]), ChannelStats("c", 3.0, 3.0, 2))
    assert constant is not None and constant[0] == 50.0 and np.isnan(constant[1])
    assert normalize(np.array([np.nan]), ChannelStats("n", np.nan, np.nan, 0)) is None


def test_normalization_is_numerically_safe_and_fixed() -> None:
    huge = np.array([-1.7e308, 0.0, 1.7e308])
    result = normalize(huge, compute_stats(pd.DataFrame({"h": huge}), ("h",))["h"])
    np.testing.assert_allclose(result, [0.0, 50.0, 100.0])  # type: ignore[arg-type]

    ints = np.array([np.iinfo(np.int64).min, 0, np.iinfo(np.int64).max])
    result = normalize(ints, compute_stats(pd.DataFrame({"i": ints}), ("i",))["i"])
    np.testing.assert_allclose(result, [0.0, 50.0, 100.0])  # type: ignore[arg-type]

    full = ChannelStats("a", 0.0, 10.0, 11)
    window = normalize(np.array([2.0, 4.0]), full)  # a zoomed/partial window keeps the full-range scale
    np.testing.assert_allclose(window, [20.0, 40.0])  # type: ignore[arg-type]


def test_plot_notices_exclusions_and_raw_data_unchanged() -> None:
    frame = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "const": [7.0, 7.0, 7.0], "empty": [np.nan] * 3},
        index=pd.Index([0.0, 0.5, 1.0], name="Time"),
    )
    original = frame.copy()
    result = build_plot(_dataset(frame, ("a", "const", "empty")))
    assert any("constant (7 V)" in n for n in result.notices)
    assert any("'empty' has no finite values" in n for n in result.notices)
    labels = [str(el.label) for el in result.plot] if hasattr(result.plot, "__iter__") else []
    assert not any("empty" in label for label in labels)
    pd.testing.assert_frame_equal(frame, original)
    assert build_plot(_dataset(frame, ("empty",))).plot is None


@pytest.mark.parametrize("mode", ["normalized", "subplots"])
def test_large_series_payload_is_bounded(mode: str) -> None:
    rows = 300_000
    t = np.arange(rows) * 1e-3
    frame = pd.DataFrame({"a": np.sin(t), "b": np.cos(t / 7)}, index=pd.Index(t, name="Time"))
    plot = build_plot(_dataset(frame, ("a", "b")), mode, width=600, height=300).plot  # type: ignore[arg-type]
    sizes = _payload_sizes(plot)
    assert sizes and max(sizes) <= 600 * 300 < rows


def test_plot_releases_source_frame() -> None:
    frame = pd.DataFrame({"a": np.arange(100_000, dtype=float)}, index=pd.Index(np.arange(100_000.0), name="Time"))
    dataset = _dataset(frame, ("a",))
    ref = weakref.ref(frame)
    result = build_plot(dataset, "normalized")
    hv.render(result.plot)
    del frame, dataset, result
    gc.collect()
    assert ref() is None


def test_preview_uses_raw_values_units_and_sample_index() -> None:
    frame = pd.DataFrame({"a": [7.0] * 3}, index=pd.RangeIndex(3, name="Sample index"))
    dataset = _dataset(frame, ("a",))
    dataset.axis_label = "Sample index"
    result = build_preview_plot(dataset)
    assert result.plot.kdims[0].name == "Sample index"
    assert result.plot.vdims[0].name == "a"
    np.testing.assert_array_equal(result.plot.dimension_values("a"), [7.0] * 3)
    assert all("50 %" not in notice for notice in result.notices)
    figure = hv.render(result.plot)
    assert figure.xaxis[0].axis_label == "Sample index" and figure.yaxis[0].axis_label == "a [V]"
    frame["a"] = np.nan
    dataset.stats.clear()
    empty = build_preview_plot(dataset)
    assert empty.plot is None and "no finite values" in empty.notices[0]


def test_large_preview_payload_and_source_lifetime() -> None:
    frame = pd.DataFrame({"a": np.sin(np.arange(100_000))}, index=pd.RangeIndex(100_000, name="Sample index"))
    dataset = _dataset(frame, ("a",))
    dataset.axis_label = "Sample index"
    ref = weakref.ref(frame)
    result = build_preview_plot(dataset, width=440)
    sizes = _payload_sizes(result.plot)
    assert sizes and max(sizes) < 100_000
    del frame, dataset, result
    gc.collect()
    assert ref() is None
