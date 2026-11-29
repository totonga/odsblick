"""Offline fakes for ODS model, queries and bulk reads, plus the opt-in live server fixture."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
from odsbox import ConI
from odsbox.model_cache import ModelCache
from odsbox.proto import ods

# (entity, base name, child relation name, child relation base name, child entity, inverse relation name)
HIERARCHY = [
    ("Project", "AoTest", "Children", "children", "TestStep", "Parent"),
    ("TestStep", "AoSubTest", "Children", "children", "MeaResult", "TestStep"),
    ("MeaResult", "AoMeasurement", "SubMatrices", "submatrices", "SubMatrix", "MeaResult"),
    ("SubMatrix", "AoSubmatrix", "LocalColumns", "local_columns", "LocalColumn", "SubMatrix"),
]
BASE_NAMES = {
    "Project": "AoTest",
    "TestStep": "AoSubTest",
    "MeaResult": "AoMeasurement",
    "SubMatrix": "AoSubmatrix",
    "LocalColumn": "AoLocalColumn",
    "MeasurementQuantity": "AoMeasurementQuantity",
}


def make_model() -> ods.Model:
    model = ods.Model()
    for aid, (name, base) in enumerate(BASE_NAMES.items(), start=1):
        entity = model.entities[name]
        entity.name, entity.base_name, entity.aid = name, base, aid
        for attr_name, attr_base, dtype in [
            ("Id", "id", ods.DataTypeEnum.DT_LONGLONG),
            ("Name", "name", ods.DataTypeEnum.DT_STRING),
        ]:
            attr = entity.attributes[attr_name]
            attr.name, attr.base_name, attr.data_type = attr_name, attr_base, dtype
    sm_rows = model.entities["SubMatrix"].attributes["SubMatrixNoRows"]
    sm_rows.name, sm_rows.base_name, sm_rows.data_type = "SubMatrixNoRows", "number_of_rows", ods.DataTypeEnum.DT_LONG
    datatype = model.entities["MeasurementQuantity"].attributes["Datatype"]
    datatype.name, datatype.base_name, datatype.data_type = "Datatype", "datatype", ods.DataTypeEnum.DT_STRING
    quantity = model.entities["LocalColumn"].relations["MeasurementQuantity"]
    quantity.name, quantity.base_name, quantity.entity_name, quantity.range_max = (
        "MeasurementQuantity",
        "measurement_quantity",
        "MeasurementQuantity",
        1,
    )
    for attr_name, attr_base in [
        ("Values", "values"),
        ("Flags", "flags"),
        ("GenerationParameters", "generation_parameters"),
    ]:
        attr = model.entities["LocalColumn"].attributes[attr_name]
        attr.name, attr.base_name = attr_name, attr_base
    for parent, _, rel_name, rel_base, child, inverse in HIERARCHY:
        rel = model.entities[parent].relations[rel_name]
        rel.name, rel.base_name, rel.entity_name, rel.inverse_name, rel.range_max = (
            rel_name,
            rel_base,
            child,
            inverse,
            -1,
        )
        inv = model.entities[child].relations[inverse]
        inv.name, inv.entity_name, inv.inverse_name, inv.range_max = inverse, parent, rel_name, 1
    return model


@dataclass
class Channel:
    name: str
    values: np.ndarray[Any, Any]
    independent: bool = False
    seq_rep: str = "external_component"
    datatype: str = "DT_DOUBLE"
    unit: str = ""


@dataclass
class Instance:
    entity: str
    iid: int
    name: str
    parent: int | None = None


@dataclass
class FakeOds:
    """In-memory ODS answering the JaQueL queries issued by odsblick."""

    instances: dict[str, list[Instance]] = field(default_factory=dict)
    channels: dict[int, list[Channel]] = field(default_factory=dict)
    queries: list[dict[str, Any]] = field(default_factory=list)
    bulk_calls: list[dict[str, Any]] = field(default_factory=list)
    fail_entities: set[str] = field(default_factory=set)
    closed: bool = False
    ignore_window_for_external: bool = True

    def __post_init__(self) -> None:
        self.mc = ModelCache(make_model())
        self.bulk = self

    # ---------------------------------------------------------------- building
    def add(self, entity: str, iid: int, name: str, parent: int | None = None) -> Instance:
        instance = Instance(entity, iid, name, parent)
        self.instances.setdefault(entity, []).append(instance)
        return instance

    def add_submatrix(self, iid: int, name: str, parent: int, channels: list[Channel]) -> None:
        self.add("SubMatrix", iid, name, parent)
        self.channels[iid] = channels
        for index, channel in enumerate(channels):
            self.add("LocalColumn", iid * 1000 + index, channel.name, iid)

    # ---------------------------------------------------------------- ConI surface
    def close(self) -> None:
        self.closed = True

    def query(self, q: dict[str, Any]) -> pd.DataFrame:
        self.queries.append(q)
        entity_key = next(k for k in q if not k.startswith("$"))
        entity = self.mc.entity(entity_key).name
        if entity in self.fail_entities:
            raise RuntimeError(f"query on {entity} failed")
        condition: dict[str, Any] = q[entity_key]
        attributes = [
            f"{name}.{nested}" if isinstance(selection, dict) else name
            for name, selection in q.get("$attributes", {}).items()
            for nested in (selection if isinstance(selection, dict) else [None])
        ]
        options = q.get("$options", {})
        rows = [i for i in self.instances.get(entity, []) if self._matches(entity, i, condition)]
        if "$orderby" in q:
            rows.sort(key=lambda i: i.iid)
        skip, limit = options.get("$rowskip", 0), options.get("$rowlimit", 0)
        rows = rows[skip:]
        if limit:
            rows = rows[:limit]
        return pd.DataFrame([{a: self._value(entity, i, a) for a in attributes} for i in rows], columns=attributes)

    def _matches(self, entity: str, instance: Instance, condition: dict[str, Any]) -> bool:
        for key, value in condition.items():
            if key in ("id", "Id"):
                if instance.iid != value:
                    return False
            elif instance.parent != value:  # any relation condition is the parent relation here
                return False
        return True

    def _value(self, entity: str, instance: Instance, attribute: str) -> Any:
        if attribute in ("id", "Id"):
            return instance.iid
        if attribute in ("name", "Name"):
            return instance.name
        if attribute in ("number_of_rows", "SubMatrixNoRows"):
            return max((len(c.values) for c in self.channels[instance.iid]), default=0)
        if entity == "LocalColumn":
            channel = self.channels[instance.parent or 0][instance.iid % 1000]
            return {
                "independent": int(channel.independent),
                "sequence_representation": channel.seq_rep,
                "measurement_quantity.Id": instance.iid,
                "measurement_quantity.Name": channel.name,
                "measurement_quantity.Datatype": channel.datatype,
                "measurement_quantity:OUTER.datatype": channel.datatype,
                "measurement_quantity:OUTER.unit:OUTER.name": channel.unit,
            }.get(attribute)
        return None

    def data_read(
        self,
        submatrix_iid: int,
        column_patterns: list[str] | None = None,
        set_independent_as_index: bool = True,
        values_start: int = 0,
        values_limit: int = 0,
        raise_on_partial_result: bool = False,
        **_: Any,
    ) -> pd.DataFrame:
        self.bulk_calls.append(
            {"submatrix": submatrix_iid, "patterns": column_patterns, "start": values_start, "limit": values_limit}
        )
        selected = [c for c in self.channels[submatrix_iid] if column_patterns is None or c.name in column_patterns]
        data = {}
        for channel in selected:
            if channel.seq_rep == "external_component" and self.ignore_window_for_external:
                data[channel.name] = channel.values
            else:
                end = None if values_limit == 0 else values_start + values_limit
                data[channel.name] = channel.values[values_start:end]
        df = pd.DataFrame(data)
        df.attrs["partial_result"] = False
        return df


def build_tree(ods_fake: FakeOds, *, rows: int = 1000, steps: int = 3) -> FakeOds:
    ods_fake.add("Project", 1, "Project A")
    ods_fake.add("Project", 2, "Project B")
    for step in range(steps):
        ods_fake.add("TestStep", 10 + step, f"Step {step}", 1)
    ods_fake.add("MeaResult", 100, "Measurement", 10)
    t = np.arange(rows, dtype=np.float64) * 0.5
    ods_fake.add_submatrix(
        200,
        "Profile_1",
        100,
        [
            Channel("Time", t, independent=True, seq_rep="implicit_linear", unit="s"),
            Channel("U_q", np.sin(t), unit="V"),
            Channel("Torque", np.cos(t) * 10, unit="Nm"),
            Channel("Label", np.zeros(rows), datatype="DT_STRING"),
        ],
    )
    ods_fake.add_submatrix(
        201, "Profile_2", 100, [Channel("Time", t, independent=True, unit="s"), Channel("U_q", t * 2, unit="V")]
    )
    return ods_fake


@pytest.fixture
def fake_ods() -> FakeOds:
    return build_tree(FakeOds())


# ---------------------------------------------------------------------------- live server (opt-in)
LIVE_URL = os.environ.get("ODSBLICK_TEST_URL", "https://docker.peak-solution.de:10032/api")
LIVE_USER = os.environ.get("ODSBLICK_TEST_USER", "Demo")
LIVE_PASSWORD = os.environ.get("ODSBLICK_TEST_PASSWORD", "mdm")


@pytest.fixture
def _con_i() -> Iterator[ConI]:
    with ConI(url=LIVE_URL, auth=(LIVE_USER, LIVE_PASSWORD), connection_timeout=30.0, request_timeout=120.0) as con_i:
        yield con_i
