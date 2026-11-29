"""Memory-conscious browsing of the ASAM ODS main hierarchy and submatrix selection."""

from __future__ import annotations

import sys
from array import array
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd
from odsbox.model_cache import ModelCache
from odsbox.proto import ods

ROOT_BASE_NAME = "AoTest"
SUBMATRIX_BASE_NAME = "AoSubmatrix"
LOCAL_COLUMN_BASE_NAME = "AoLocalColumn"
BULK_ATTRIBUTE_BASE_NAMES = frozenset({"values", "flags", "generation_parameters"})
_CHILD_RELATION_BY_BASE = {"aomeasurement": "submatrices", "aosubmatrix": "local_columns"}

NodeKey = tuple[str, int]


class QueryConnection(Protocol):
    """The part of ``odsbox.ConI`` used for browsing."""

    @property
    def mc(self) -> ModelCache: ...

    def query(self, jaquel_query: dict[str, Any]) -> pd.DataFrame: ...


class HierarchyError(RuntimeError):
    """Raised for malformed server responses or invalid browse requests."""


@dataclass(frozen=True, slots=True)
class NodeRef:
    """Lightweight reference to an instance. Identity is ``(entity, iid)``; ``name`` is a display hint."""

    entity: str
    base_name: str
    iid: int
    name: str

    @property
    def key(self) -> NodeKey:
        return (self.entity, self.iid)

    @property
    def is_submatrix(self) -> bool:
        return self.base_name.casefold() == SUBMATRIX_BASE_NAME.casefold()


@dataclass(frozen=True, slots=True)
class Window:
    """A bounded, filtered view of one branch's children."""

    parent: NodeRef | None
    entity: str | None
    items: tuple[NodeRef, ...]
    total: int
    matching: int
    offset: int
    limit: int
    filter_text: str = ""

    @property
    def has_more(self) -> bool:
        return self.offset + len(self.items) < self.matching

    @property
    def has_previous(self) -> bool:
        return self.offset > 0


@dataclass(frozen=True, slots=True)
class _Listing:
    entity: str
    base_name: str
    ids: array[int]
    names: tuple[str, ...]
    nbytes: int

    def node(self, index: int) -> NodeRef:
        return NodeRef(self.entity, self.base_name, self.ids[index], self.names[index])


_LISTING_OVERHEAD = 256  # listing instance, cache entry and key


def _listing_bytes(ids: array[int], names: tuple[str, ...]) -> int:
    return sys.getsizeof(ids) + sys.getsizeof(names) + sum(sys.getsizeof(name) for name in names) + _LISTING_OVERHEAD


class SubmatrixSelection:
    """Ordered, identity-based set of selected submatrices. Independent from any listing cache."""

    def __init__(self) -> None:
        self._items: OrderedDict[NodeKey, NodeRef] = OrderedDict()

    def add(self, node: NodeRef) -> bool:
        if not node.is_submatrix:
            raise HierarchyError(f"Only submatrices can be selected, not {node.base_name} '{node.name}'")
        if node.key in self._items:
            return False
        self._items[node.key] = node
        return True

    def remove(self, key: NodeKey) -> bool:
        return self._items.pop(key, None) is not None

    def clear(self) -> None:
        self._items.clear()

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __iter__(self) -> Iterator[NodeRef]:
        return iter(tuple(self._items.values()))

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> tuple[NodeRef, ...]:
        return tuple(self._items.values())


class HierarchyBrowser:
    """Browse ``AoTest -> ... -> AoSubmatrix -> AoLocalColumn`` using a borrowed connection.

    Opened branches are fetched completely (ID/name only) in ``query_batch_size`` batches and cached in a
    byte-budgeted LRU. Searches and pages over cached branches issue no server request. Not thread-safe:
    use it from one worker at a time.
    """

    def __init__(
        self,
        con_i: QueryConnection,
        *,
        page_size: int = 200,
        query_batch_size: int = 2000,
        cache_budget_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if page_size <= 0 or query_batch_size <= 0:
            raise ValueError("page_size and query_batch_size must be positive")
        if cache_budget_bytes < 0:
            raise ValueError("cache_budget_bytes must not be negative")
        self._con_i = con_i
        self.page_size = page_size
        self.query_batch_size = query_batch_size
        self.cache_budget_bytes = cache_budget_bytes
        self._cache: OrderedDict[NodeKey | None, _Listing] = OrderedDict()
        self._cache_bytes = 0
        self.selection = SubmatrixSelection()

    @property
    def mc(self) -> ModelCache:
        return self._con_i.mc

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    def root_entity(self) -> ods.Model.Entity:
        return self.mc.entity_by_base_name(ROOT_BASE_NAME)

    def child_relation(self, entity_name: str) -> ods.Model.Relation | None:
        entity = self.mc.entity(entity_name)
        relation_name = _CHILD_RELATION_BY_BASE.get(entity.base_name.casefold(), "children")
        return self.mc.relation_no_throw(entity, relation_name)

    def has_child_relation(self, node: NodeRef) -> bool:
        return self.child_relation(node.entity) is not None

    def roots(self, filter_text: str = "", offset: int = 0, limit: int | None = None) -> Window:
        return self._window(None, filter_text, offset, limit)

    def children(self, parent: NodeRef, filter_text: str = "", offset: int = 0, limit: int | None = None) -> Window:
        return self._window(parent, filter_text, offset, limit)

    def find_child(self, parent: NodeRef | None, key: NodeKey) -> NodeRef | None:
        """Return the current child of ``parent`` with identity ``key``, or None if it no longer exists."""
        listing = self._listing(parent)
        if listing is None or listing.entity != key[0]:
            return None
        try:
            index = listing.ids.index(key[1])
        except ValueError:
            return None
        return listing.node(index)

    def lookup(self, entity_name: str, iid: int) -> NodeRef | None:
        entity = self.mc.entity(entity_name)
        df = self._con_i.query({entity.name: {"id": iid}, "$attributes": {"id": 1, "name": 1}})
        if df.empty:
            return None
        return NodeRef(entity.name, entity.base_name, int(df.iloc[0]["id"]), as_name(df.iloc[0]["name"]))

    def instance_info(self, node: NodeRef) -> dict[str, Any]:
        """Metadata of one instance; bulk attributes of local columns are never requested."""
        entity = self.mc.entity(node.entity)
        is_local_column = entity.base_name.casefold() == LOCAL_COLUMN_BASE_NAME.casefold()
        attributes = {
            attr.name: 1
            for attr in entity.attributes.values()
            if not (is_local_column and attr.base_name in BULK_ATTRIBUTE_BASE_NAMES)
        }
        if is_local_column:
            mq_e = self.mc.entity_by_base_name("AoMeasurementQuantity")
            attributes.update({"measurement_quantity": {attr.name: 1 for attr in mq_e.attributes.values()}})

        df = self._con_i.query({entity.name: {"id": node.iid}, "$attributes": attributes})
        if df.empty:
            raise HierarchyError(f"{entity.name} with id {node.iid} no longer exists")
        record = df.iloc[0].to_dict()

        return {str(k): (None if is_missing(v) else v) for k, v in record.items()}

    def invalidate(self, parent: NodeRef | None = None) -> None:
        listing = self._cache.pop(None if parent is None else parent.key, None)
        if listing is not None:
            self._cache_bytes -= listing.nbytes

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def _window(self, parent: NodeRef | None, filter_text: str, offset: int, limit: int | None) -> Window:
        if offset < 0:
            raise ValueError("offset must not be negative")
        limit = self.page_size if limit is None else limit
        if limit <= 0:
            raise ValueError("limit must be positive")
        listing = self._listing(parent)
        if listing is None:
            return Window(parent, None, (), 0, 0, 0, limit, filter_text)
        needle = filter_text.strip().casefold()
        items: list[NodeRef] = []
        matching = 0
        end = offset + limit
        for index, name in enumerate(listing.names):
            if needle and needle not in name.casefold():
                continue
            if offset <= matching < end:
                items.append(listing.node(index))
            matching += 1
        return Window(parent, listing.entity, tuple(items), len(listing.ids), matching, offset, limit, filter_text)

    def _listing(self, parent: NodeRef | None) -> _Listing | None:
        key = None if parent is None else parent.key
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        if parent is None:
            entity = self.root_entity()
            condition: dict[str, Any] = {}
        else:
            relation = self.child_relation(parent.entity)
            if relation is None:
                return None
            entity = self.mc.entity(relation.entity_name)
            condition = {relation.inverse_name: parent.iid}
        listing = self._fetch(entity, condition)
        self._admit(key, listing)
        return listing

    def _fetch(self, entity: ods.Model.Entity, condition: dict[str, Any]) -> _Listing:
        rows: list[tuple[str, int]] = []
        last_id: int | None = None
        skip = 0
        while True:
            df = self._con_i.query(
                {
                    entity.name: dict(condition),
                    "$attributes": {"id": 1, "name": 1},
                    "$orderby": {"id": 1},
                    "$options": {"$rowlimit": self.query_batch_size, "$rowskip": skip},
                }
            )
            if len(df) > self.query_batch_size:
                raise HierarchyError(f"Server returned {len(df)} rows for a batch of {self.query_batch_size}")
            if df.empty:
                pairs: list[tuple[Any, Any]] = []
            elif {"id", "name"} <= set(df.columns):
                pairs = list(zip(df["id"], df["name"], strict=True))
            else:
                raise HierarchyError(f"Unexpected columns for {entity.name}: {list(df.columns)}")
            for iid_value, name_value in pairs:
                if is_missing(iid_value):
                    raise HierarchyError(f"Missing id in {entity.name} listing")
                iid = int(iid_value)
                if last_id is not None and iid <= last_id:
                    raise HierarchyError(f"Unordered or repeated id {iid} in {entity.name} listing")
                last_id = iid
                rows.append((as_name(name_value), iid))
            if len(df) < self.query_batch_size:
                break
            skip += self.query_batch_size
        rows.sort(key=lambda row: (row[0].casefold(), row[1]))
        ids = array("q", (iid for _, iid in rows))
        names = tuple(name for name, _ in rows)
        return _Listing(entity.name, entity.base_name, ids, names, _listing_bytes(ids, names))

    def _admit(self, key: NodeKey | None, listing: _Listing) -> None:
        if listing.nbytes > self.cache_budget_bytes:
            return  # served once without caching; never truncated
        while self._cache and self._cache_bytes + listing.nbytes > self.cache_budget_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= evicted.nbytes
        self._cache[key] = listing
        self._cache_bytes += listing.nbytes


def is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def as_name(value: Any) -> str:
    return "" if is_missing(value) else str(value)
