"""Normalization statistics and hvPlot construction for loaded datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import holoviews as hv
import hvplot.pandas  # noqa: F401  # registers DataFrame.hvplot
import numpy as np
import pandas as pd
from holoviews.operation.downsample import downsample1d

from .data import Dataset

PlotMode = Literal["normalized", "subplots"]
LARGE_SERIES_ROWS = 50_000
NORMALIZED_LABEL = "% of channel range"


@dataclass(frozen=True, slots=True)
class ChannelStats:
    """Finite-value extrema of one channel over the loaded row range."""

    name: str
    minimum: float
    maximum: float
    finite_count: int

    @property
    def constant(self) -> bool:
        return self.finite_count > 0 and self.minimum == self.maximum


@dataclass(frozen=True, slots=True)
class PlotResult:
    plot: Any
    notices: tuple[str, ...]


def compute_stats(frame: pd.DataFrame, channels: tuple[str, ...]) -> dict[str, ChannelStats]:
    stats: dict[str, ChannelStats] = {}
    for name in channels:
        values = _as_float(frame[name])
        finite = np.isfinite(values)
        count = int(finite.sum())
        if count:
            stats[name] = ChannelStats(name, float(values[finite].min()), float(values[finite].max()), count)
        else:
            stats[name] = ChannelStats(name, float("nan"), float("nan"), 0)
    return stats


def normalize(values: np.ndarray[Any, Any] | pd.Series[Any], stats: ChannelStats) -> np.ndarray[Any, Any] | None:
    """Map values to 0-100 % of the channel's fixed range. Constants map to 50 %, non-finite values stay NaN."""
    if stats.finite_count == 0:
        return None
    data = _as_float(values)
    finite = np.isfinite(data)
    if stats.constant:
        return np.where(finite, 50.0, np.nan)
    # halves avoid overflow for ranges spanning almost the whole float64 domain
    low = stats.minimum * 0.5
    span = stats.maximum * 0.5 - low
    with np.errstate(invalid="ignore", over="ignore"):
        result = (data * 0.5 - low) / span * 100.0
    np.clip(result, 0.0, 100.0, out=result)
    result[~finite] = np.nan
    return result


def channel_label(name: str, unit: str) -> str:
    return f"{name} [{unit}]" if unit else name


def build_plot(
    dataset: Dataset,
    mode: PlotMode = "normalized",
    *,
    width: int = 900,
    height: int = 320,
    large_rows: int = LARGE_SERIES_ROWS,
    title: str | None = None,
) -> PlotResult:
    """Build an hvPlot object for ``dataset``. Large series are downsampled/rasterized for bounded payload."""
    frame = dataset.frame
    stats: dict[str, ChannelStats] = dataset.stats.get("channels") or compute_stats(frame, dataset.request.channels)
    notices: list[str] = []
    plottable = []
    for name in dataset.request.channels:
        s = stats[name]
        if s.finite_count == 0:
            notices.append(f"'{name}' has no finite values in the loaded range and is not plotted.")
            continue
        if s.constant:
            unit = dataset.units.get(name, "")
            notices.append(f"'{name}' is constant ({s.minimum:g}{' ' + unit if unit else ''}); shown at 50 %.")
        plottable.append(name)
    if not plottable:
        return PlotResult(None, tuple(notices))
    large = len(frame) > large_rows
    title = dataset.stats.get("title", "") if title is None else title
    if mode == "normalized":
        return PlotResult(_normalized_overlay(dataset, plottable, stats, large, width, height, title), tuple(notices))
    return PlotResult(_subplots(dataset, plottable, large, width, height, title), tuple(notices))


def build_preview_plot(dataset: Dataset, *, width: int = 440, height: int = 260) -> PlotResult:
    """Plot one channel in its original units against the request's sample index."""
    name = dataset.request.channels[0]
    stats = dataset.stats.get("channels") or compute_stats(dataset.frame, (name,))
    if stats[name].finite_count == 0:
        return PlotResult(None, (f"'{name}' has no finite values in the preview range.",))
    notices = list(dataset.notices)
    if stats[name].constant:
        notices.append(f"'{name}' is constant ({stats[name].minimum:g}); shown in original units.")
    # Array-backed coordinates avoid pandas RangeIndex slicing with floating-point zoom bounds.
    axis = "Sample index" if name != "Sample index" else "_sample_index"
    plot = hv.Curve(
        {axis: dataset.frame.index.to_numpy(), name: dataset.frame[name].to_numpy()},
        kdims=[axis],
        vdims=[name],
        datatype=["dictionary"],
    )
    if len(dataset.frame) > LARGE_SERIES_ROWS:
        plot = downsample1d(plot, algorithm="minmax-lttb", width=width)
    plot = plot.opts(
        xlabel=dataset.axis_label,
        ylabel=channel_label(name, dataset.units.get(name, "")),
        width=width,
        height=height,
        tools=["hover"],
    )
    return PlotResult(plot, tuple(notices))


def _normalized_overlay(
    dataset: Dataset,
    names: list[str],
    stats: dict[str, ChannelStats],
    large: bool,
    width: int,
    height: int,
    title: str,
) -> Any:
    columns: dict[str, np.ndarray[Any, Any]] = {}
    for name in names:
        s = stats[name]
        normalized = normalize(dataset.frame[name], s)
        assert normalized is not None
        unit = dataset.units.get(name, "")
        if s.constant:
            label = f"{channel_label(name, unit)} = {s.minimum:g} (constant)"
        else:
            label = f"{channel_label(name, unit)}: {s.minimum:g} … {s.maximum:g}"
        columns[label] = normalized
    normalized_df = pd.DataFrame(columns, index=dataset.frame.index, copy=False)
    options: dict[str, Any] = {"downsample": "minmax-lttb"} if large else {}
    return normalized_df.hvplot.line(
        y=list(columns),
        ylabel=NORMALIZED_LABEL,
        xlabel=dataset.axis_label,
        ylim=(-2, 102),
        width=width,
        height=height,
        title=title,
        legend="right",
        responsive=False,
        **options,
    )


def _subplots(dataset: Dataset, names: list[str], large: bool, width: int, height: int, title: str) -> Any:
    plots = []
    sub_height = max(height // 2, 160)
    for index, name in enumerate(names):
        options: dict[str, Any] = {"rasterize": True, "cnorm": "eq_hist", "colorbar": False} if large else {}
        plot = dataset.frame.hvplot.line(
            y=name,
            ylabel=channel_label(name, dataset.units.get(name, "")),
            xlabel=dataset.axis_label,
            width=width,
            height=sub_height,
            title=title if index == 0 else "",
            **options,
        )
        plots.append(plot)
    return hv.Layout(plots).cols(1)


def _as_float(values: np.ndarray[Any, Any] | pd.Series[Any]) -> np.ndarray[Any, Any]:
    if isinstance(values, pd.Series):
        return values.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.asarray(values, dtype=np.float64)
