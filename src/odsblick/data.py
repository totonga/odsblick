"""Memory-aware loading of submatrix data through ``con_i.bulk.data_read``."""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd
from odsbox.model_cache import ModelCache

from .hierarchy import as_name, is_missing

SAMPLE_INDEX_AXIS = ""
"""Axis choice meaning 'plot against the sample (row) index', labeled explicitly as such."""

_DTYPE_WIDTH = {
    "DT_BYTE": 1,
    "DT_BOOLEAN": 1,
    "DT_SHORT": 2,
    "DT_LONG": 4,
    "DT_FLOAT": 4,
    "DT_LONGLONG": 8,
    "DT_DOUBLE": 8,
    "DT_DATE": 8,
}
_UNKNOWN_WIDTH = 16
_IMPLICIT = {"implicit_constant", "implicit_linear", "implicit_saw"}
# Implicit representations are expanded by odsbox into Python lists (pointer + boxed numpy scalar).
_PY_LIST_BYTES_PER_SAMPLE = 8 + 32
_NORMALIZED_WIDTH = 8


class BulkConnection(Protocol):
    @property
    def mc(self) -> ModelCache: ...

    @property
    def bulk(self) -> Any: ...

    def query(self, jaquel_query: dict[str, Any]) -> pd.DataFrame: ...


class LoadError(RuntimeError):
    """Raised when a load cannot be performed safely or the server result is inconsistent."""


class BudgetExceededError(LoadError):
    """Raised when a request does not fit the retained-data budget."""


class LoadCancelledError(LoadError):
    """Raised when a load is cancelled between channel reads."""


@dataclass(frozen=True, slots=True)
class ChannelInfo:
    id: int
    name: str
    independent: bool
    sequence_representation: str
    datatype: str
    unit: str

    @property
    def is_numeric(self) -> bool:
        return self.datatype in _DTYPE_WIDTH or self.datatype == ""

    @property
    def can_preview(self) -> bool:
        return self.datatype in _DTYPE_WIDTH and self.datatype != "DT_DATE"

    @property
    def width(self) -> int:
        return _DTYPE_WIDTH.get(self.datatype, _UNKNOWN_WIDTH)

    @property
    def width_known(self) -> bool:
        return self.datatype in _DTYPE_WIDTH

    @property
    def is_implicit(self) -> bool:
        return self.sequence_representation in _IMPLICIT


@dataclass(frozen=True, slots=True)
class SubmatrixInfo:
    submatrix_id: int
    name: str
    number_of_rows: int
    channels: tuple[ChannelInfo, ...]

    def channel(self, name: str) -> ChannelInfo:
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise LoadError(f"Submatrix '{self.name}' has no local column '{name}'")

    @property
    def independent_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.channels if c.independent)

    @property
    def plottable_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.channels if not c.independent and c.is_numeric and c.datatype != "DT_DATE")

    def default_axis(self) -> str | None:
        """The single independent column, or None if the axis is missing or ambiguous."""
        names = self.independent_names
        return names[0] if len(names) == 1 else None


@dataclass(frozen=True, slots=True)
class LoadRequest:
    submatrix_id: int
    channels: tuple[str, ...]
    axis: str
    start: int
    count: int

    def key(self, context: str) -> tuple[Any, ...]:
        return (context, self.submatrix_id, self.channels, self.axis, self.start, self.count)


@dataclass(frozen=True, slots=True)
class Estimate:
    resident_bytes: int
    transient_bytes: int
    exact: bool
    problems: tuple[str, ...] = ()

    @property
    def peak_bytes(self) -> int:
        return self.resident_bytes + self.transient_bytes


@dataclass(eq=False)
class Dataset:
    key: tuple[Any, ...]
    request: LoadRequest
    frame: pd.DataFrame
    units: dict[str, str]
    axis_label: str
    nbytes: int
    pins: int = 0
    stats: dict[str, Any] = field(default_factory=dict)
    channel_ids: dict[str, int] = field(default_factory=dict)
    reusable: bool = True
    notices: tuple[str, ...] = ()


def read_submatrix_info(con_i: BulkConnection, submatrix_id: int) -> SubmatrixInfo:
    """Read number_of_rows and local-column metadata; never requests bulk values."""
    sm = con_i.query({"AoSubmatrix": {"id": submatrix_id}, "$attributes": {"id": 1, "name": 1, "number_of_rows": 1}})
    if sm.empty:
        raise LoadError(f"Submatrix {submatrix_id} no longer exists")
    rows_value = sm.iloc[0]["number_of_rows"]
    if is_missing(rows_value) or int(rows_value) < 0:
        raise LoadError(f"Submatrix {submatrix_id} has no valid number_of_rows")
    lcs = con_i.query(
        {
            "AoLocalColumn": {"submatrix": submatrix_id},
            "$attributes": {
                "id": 1,
                "name": 1,
                "independent": 1,
                "sequence_representation": 1,
                "measurement_quantity:OUTER.datatype": 1,
                "measurement_quantity:OUTER.unit:OUTER.name": 1,
            },
            "$orderby": {"id": 1},
        }
    )
    channels = tuple(
        ChannelInfo(
            id=int(row["id"]),
            name=as_name(row["name"]),
            independent=(not is_missing(row["independent"])) and int(row["independent"]) != 0,
            sequence_representation=as_name(row["sequence_representation"]),
            datatype=as_name(row["measurement_quantity:OUTER.datatype"]),
            unit=as_name(row["measurement_quantity:OUTER.unit:OUTER.name"]),
        )
        for _, row in lcs.iterrows()
    )
    return SubmatrixInfo(submatrix_id, as_name(sm.iloc[0]["name"]), int(rows_value), channels)


def pattern_conflicts(info: SubmatrixInfo, name: str) -> tuple[str, ...]:
    """Other channel names that a wildcard-containing name would also match in ``data_read``."""
    if "*" not in name and "?" not in name:
        return ()
    regex = re.compile(re.escape(name).replace(r"\*", ".*").replace(r"\?", "."), re.DOTALL)
    return tuple(c.name for c in info.channels if c.name != name and regex.fullmatch(c.name))


def validate_request(info: SubmatrixInfo, request: LoadRequest) -> list[str]:
    problems: list[str] = []
    if not request.channels:
        problems.append("Select at least one channel.")
    if request.start < 0 or request.count <= 0:
        problems.append("Start must be >= 0 and count must be positive.")
    elif request.start + request.count > info.number_of_rows:
        problems.append(f"Rows {request.start}..{request.start + request.count} exceed {info.number_of_rows} rows.")
    names = list(request.channels) + ([request.axis] if request.axis != SAMPLE_INDEX_AXIS else [])
    for name in names:
        if sum(c.name == name for c in info.channels) > 1:
            problems.append(f"Local-column name '{name}' is ambiguous.")
            continue
        try:
            channel = info.channel(name)
        except LoadError as exc:
            problems.append(str(exc))
            continue
        if not channel.is_numeric:
            problems.append(f"Channel '{name}' has non-numeric type {channel.datatype}.")
        elif name in request.channels and channel.datatype == "DT_DATE":
            problems.append(f"Date channel '{name}' can only be used as axis.")
        conflicts = pattern_conflicts(info, name)
        if conflicts:
            problems.append(
                f"Channel name '{name}' contains wildcards and would also match {', '.join(conflicts)}; "
                "it cannot be loaded exactly."
            )
    if request.axis != SAMPLE_INDEX_AXIS and request.axis in request.channels:
        problems.append(f"Axis '{request.axis}' is also selected as a channel.")
    return problems


def estimate(info: SubmatrixInfo, request: LoadRequest, *, cached_names: tuple[str, ...] = ()) -> Estimate:
    """Conservative estimate of retained bytes and the transient peak of one channel read."""
    problems = tuple(validate_request(info, request))
    count = max(request.count, 0)
    names = list(request.channels) + ([request.axis] if request.axis != SAMPLE_INDEX_AXIS else [])
    resident = 0  # the axis channel becomes the index; a sample index is a RangeIndex without storage
    transient = 0
    exact = True
    windowed = request.start != 0 or count != info.number_of_rows
    for name in names:
        try:
            channel = info.channel(name)
        except LoadError:
            continue
        exact = exact and channel.width_known
        resident += count * channel.width
        if name in request.channels:
            resident += count * _NORMALIZED_WIDTH
        if name in cached_names:
            continue
        if channel.is_implicit:
            read = count * (_PY_LIST_BYTES_PER_SAMPLE + channel.width)
        else:
            # servers may ignore the value window for explicit/external columns and return all rows
            rows = info.number_of_rows if windowed else count
            read = 2 * rows * channel.width
        transient = max(transient, read)
    return Estimate(resident, transient, exact, problems)


class DataStore:
    """Session-local, budgeted store of loaded datasets. Pinned datasets are never evicted."""

    def __init__(self, budget_bytes: int = 3_000_000_000) -> None:
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be positive")
        self.budget_bytes = budget_bytes
        self._entries: OrderedDict[tuple[Any, ...], Dataset] = OrderedDict()
        self._lock = threading.RLock()
        self._reserved_bytes = 0
        self._generation = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def resident_bytes(self) -> int:
        with self._lock:
            return sum(d.nbytes for d in self._entries.values())

    @property
    def pinned_bytes(self) -> int:
        with self._lock:
            return sum(d.nbytes for d in self._entries.values() if d.pins)

    def get(self, key: tuple[Any, ...]) -> Dataset | None:
        with self._lock:
            dataset = self._entries.get(key)
            if dataset is not None and dataset.reusable:
                self._entries.move_to_end(key)
                return dataset
            return None

    def acquire(self, key: tuple[Any, ...], info: SubmatrixInfo) -> Dataset | None:
        with self._lock:
            dataset = self.get(key)
            if dataset is None or any(info.channel(name).id != iid for name, iid in dataset.channel_ids.items()):
                return None
            dataset.pins += 1
            return dataset

    def check(self, est: Estimate) -> None:
        """Raise BudgetExceededError unless ``est`` fits after evicting unpinned datasets."""
        with self._lock:
            available = self.budget_bytes - self.pinned_bytes - self._reserved_bytes
            if est.peak_bytes > available:
                raise BudgetExceededError(
                    f"Request needs about {_fmt(est.peak_bytes)} (incl. {_fmt(est.transient_bytes)} transient) "
                    f"but only {_fmt(max(available, 0))} of the {_fmt(self.budget_bytes)} budget is free. "
                    "Select fewer channels, a smaller row range, or unload other data."
                )

    @contextmanager
    def reserve(self, est: Estimate, generation: int) -> Iterator[None]:
        with self._lock:
            if generation != self._generation:
                raise LoadCancelledError("Load superseded by refresh or disconnect")
            self.check(est)
            self.make_room(est.peak_bytes + self._reserved_bytes)
            self._reserved_bytes += est.peak_bytes
        try:
            yield
        finally:
            with self._lock:
                self._reserved_bytes -= est.peak_bytes

    def make_room(self, needed: int) -> None:
        with self._lock:
            for key in [k for k, d in self._entries.items() if not d.pins]:
                if sum(d.nbytes for d in self._entries.values()) + needed <= self.budget_bytes:
                    break
                del self._entries[key]

    def add(self, dataset: Dataset, *, generation: int | None = None, reserved: int = 0, pin: bool = False) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                raise LoadCancelledError("Load superseded by refresh or disconnect")
            used = sum(d.nbytes for d in self._entries.values())
            if used + dataset.nbytes + self._reserved_bytes - reserved > self.budget_bytes:
                raise BudgetExceededError(
                    f"Loaded data ({_fmt(dataset.nbytes)}) exceeds the remaining budget; it was discarded."
                )
            if dataset.key in self._entries:
                raise LoadError("Dataset is already cached")
            self._entries[dataset.key] = dataset
            if pin:
                dataset.pins += 1

    def pin(self, key: tuple[Any, ...]) -> None:
        with self._lock:
            self._entries[key].pins += 1

    def unpin(self, key: tuple[Any, ...], *, drop: bool = False) -> None:
        with self._lock:
            dataset = self._entries.get(key)
            if dataset is None:
                return
            dataset.pins = max(dataset.pins - 1, 0)
            if (drop or not dataset.reusable) and dataset.pins == 0:
                del self._entries[key]

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            for key, dataset in list(self._entries.items()):
                dataset.reusable = False
                if not dataset.pins:
                    del self._entries[key]

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._entries.clear()

    @contextmanager
    def covering(self, info: SubmatrixInfo, request: LoadRequest, context: str) -> Iterator[dict[str, Dataset]]:
        sources: dict[str, Dataset] = {}
        names = list(request.channels) + ([] if request.axis == SAMPLE_INDEX_AXIS else [request.axis])
        with self._lock:
            for name in names:
                for dataset in reversed(list(self._entries.values())):
                    source = dataset.request
                    if (
                        dataset.reusable
                        and dataset.key[0] == context
                        and source.submatrix_id == info.submatrix_id
                        and dataset.channel_ids.get(name) == info.channel(name).id
                        and source.start <= request.start
                        and source.start + source.count >= request.start + request.count
                    ):
                        sources[name] = dataset
                        dataset.pins += 1
                        self._entries.move_to_end(dataset.key)
                        break
        try:
            yield sources
        finally:
            for dataset in sources.values():
                self.unpin(dataset.key)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def load(
    con_i: BulkConnection,
    info: SubmatrixInfo,
    request: LoadRequest,
    *,
    context: str,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int, int], None] = lambda done, total: None,
    cached: Callable[[str], np.ndarray[Any, Any] | None] = lambda name: None,
) -> Dataset:
    """Load ``request`` one channel at a time via ``con_i.bulk.data_read`` and assemble a DataFrame."""
    problems = validate_request(info, request)
    if problems:
        raise LoadError(" ".join(problems))
    names: list[str] = ([] if request.axis == SAMPLE_INDEX_AXIS else [request.axis]) + list(request.channels)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    total = len(names)
    notices: list[str] = []
    for done, name in enumerate(names):
        if cancelled():
            raise LoadCancelledError("Load cancelled")
        progress(done, total)
        values = cached(name)
        arrays[name] = _read_channel(con_i, info, request, name, notices=notices) if values is None else values
    if cancelled():
        raise LoadCancelledError("Load cancelled")
    progress(total, total)

    if request.axis == SAMPLE_INDEX_AXIS:
        index: pd.Index[Any] = pd.RangeIndex(request.start, request.start + request.count, name="Sample index")
        axis_label = "Sample index"
    else:
        index = pd.Index(arrays.pop(request.axis), name=request.axis, copy=False)
        unit = info.channel(request.axis).unit
        axis_label = f"{request.axis} [{unit}]" if unit else request.axis
    frame = pd.DataFrame({name: arrays.pop(name) for name in request.channels}, index=index, copy=False)
    frame_bytes = int(frame.memory_usage(index=True, deep=True).sum())
    # reserve the normalized float64 working copy that the overlay plot derives from the raw values
    derived_bytes = request.count * _NORMALIZED_WIDTH * len(request.channels)
    units = {c.name: c.unit for c in info.channels if c.name in request.channels or c.name == request.axis}
    identities = {name: info.channel(name).id for name in names}
    return Dataset(
        request.key(context),
        request,
        frame,
        units,
        axis_label,
        frame_bytes + derived_bytes,
        channel_ids=identities,
        notices=tuple(notices),
    )


def load_cached(
    store: DataStore,
    con_i: BulkConnection,
    info: SubmatrixInfo,
    request: LoadRequest,
    *,
    context: str,
    generation: int,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> Dataset:
    """Return a pinned dataset. Call on the serialized ODS worker; the consumer must release its pin."""
    problems = validate_request(info, request)
    if problems:
        raise LoadError(" ".join(problems))
    if cancelled() or generation != store.generation:
        raise LoadCancelledError("Load cancelled")
    names = request.channels + (() if request.axis == SAMPLE_INDEX_AXIS else (request.axis,))
    key = (*request.key(context), tuple((name, info.channel(name).id) for name in names))
    resident = store.acquire(key, info)
    if resident is not None:
        return resident
    with store.covering(info, request, context) as sources:
        est = estimate(info, request, cached_names=tuple(sources))
        with store.reserve(est, generation):

            def cached(name: str) -> np.ndarray[Any, Any] | None:
                source = sources.get(name)
                if source is None:
                    return None
                start = request.start - source.request.start
                values = source.frame.index.to_numpy() if source.request.axis == name else source.frame[name].to_numpy()
                return values[start : start + request.count].copy()

            dataset = load(con_i, info, request, context=context, cancelled=cancelled, progress=progress, cached=cached)
            dataset.key = key
            if cancelled():
                raise LoadCancelledError("Load cancelled")
            store.add(dataset, generation=generation, reserved=est.peak_bytes, pin=True)
            return dataset


def _read_channel(
    con_i: BulkConnection, info: SubmatrixInfo, request: LoadRequest, name: str, *, notices: list[str] | None = None
) -> np.ndarray[Any, Any]:
    df: pd.DataFrame = con_i.bulk.data_read(
        info.submatrix_id,
        column_patterns=[name],
        set_independent_as_index=False,
        values_start=request.start,
        values_limit=request.count,
        raise_on_partial_result=True,
    )
    columns = [str(c) for c in df.columns]
    if columns != [name]:
        raise LoadError(f"Reading '{name}' returned columns {columns}")
    if df.attrs.get("partial_result"):
        raise LoadError(f"Server returned a partial result for '{name}'")
    values = df[name].to_numpy()
    del df
    if len(values) == request.count:
        result = values
    elif len(values) == info.number_of_rows and request.start + request.count <= len(values):
        # the server ignored the value window (e.g. external components); keep only the requested rows
        result = values[request.start : request.start + request.count].copy()
        if notices is not None:
            notices.append(
                f"Server ignored the value limit for '{name}' and returned {len(values):,} values; "
                f"only {request.count:,} were retained."
            )
    else:
        raise LoadError(
            f"Channel '{name}' returned {len(values)} values; expected {request.count} "
            f"(or all {info.number_of_rows} rows)"
        )
    if result.dtype == object:
        try:
            result = np.asarray(result, dtype=np.float64)
        except (TypeError, ValueError):
            raise LoadError(f"Channel '{name}' did not return numeric values") from None
    if result.dtype.kind not in "biuf" and not (info.channel(name).datatype == "DT_DATE" and result.dtype.kind == "M"):
        raise LoadError(f"Channel '{name}' did not return real numeric values")
    return result


def _fmt(nbytes: int) -> str:
    return format_bytes(nbytes)


def format_bytes(nbytes: float) -> str:
    value = float(nbytes)
    for unit in ("B", "KB", "MB"):
        if abs(value) < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.2f} GB"
