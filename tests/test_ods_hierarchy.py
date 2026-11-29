import logging
from collections.abc import Hashable
from typing import Any

import pandas as pd
import pytest
from odsbox import ConI
from odsbox.proto import ods

pytestmark = pytest.mark.integration


def test_con_i(_con_i: ConI) -> None:
    assert _con_i is not None


def get_instance_info(con_i: ConI, entity: ods.Model.Entity, iid: int) -> dict[Hashable, Any]:
    attributes = (
        {
            attr.name: 1
            for _, attr in entity.attributes.items()
            if attr.base_name not in {"values", "flags", "generation_parameters"}
        }
        if entity.base_name == "AoLocalColumn"
        else {attr.name: 1 for _, attr in entity.attributes.items()}
    )

    df = con_i.query(
        {
            entity.name: {
                "id": iid,
            },
            "$attributes": attributes,
        }
    )
    assert not df.empty, f"No instance found for entity {entity.name} with id {iid}"

    return df.to_dict(orient="records")[0]


def test_browse_hierarchy(_con_i: ConI) -> None:
    log = logging.getLogger(__name__)
    con_i = _con_i
    mc = con_i.mc

    query_template = {
        "$attributes": {"name": 1, "id": 1},
        "$options": {"$rowlimit": 200},
    }

    # starting point is AoTest
    start_e: ods.Model.Entity = mc.entity_by_base_name("AoTest")

    curr_e: ods.Model.Entity | None = start_e
    curr_instance: tuple[str, int] | None = None
    curr_query: dict[str, dict[Any, Any]] | None = {
        start_e.name: {},
        **query_template,
    }
    while curr_e is not None:
        curr_instances_df = con_i.query(curr_query) if curr_query is not None else pd.DataFrame()
        log.info(
            "Number of current instances for entity %s: %d",
            curr_e.name,
            len(curr_instances_df),
        )

        curr_instance = (
            (curr_instances_df.iloc[0]["name"], curr_instances_df.iloc[0]["id"])
            if not curr_instances_df.empty
            else None
        )
        # if info is shown
        instance_info = get_instance_info(con_i, curr_e, curr_instance[1]) if curr_instance is not None else None
        assert instance_info, (
            f"No instance info found for entity {curr_e.name} with id {curr_instance[1]}"
            if curr_instance is not None
            else True
        )

        children_rel_name = {
            "AoSubmatrix": "local_columns",
            "AoMeasurement": "submatrices",
        }.get(curr_e.base_name, "children")

        children_r = mc.relation_no_throw(curr_e, children_rel_name)
        if children_r is None:
            log.info("No children found for entity %s", curr_e.base_name)
            curr_e = None
            continue

        children_e = mc.entity(children_r.entity_name)
        log.info(
            "Found child entity %s for entity %s",
            children_e.name,
            curr_e.name,
        )

        children_query = (
            {
                children_e.name: {children_r.inverse_name: curr_instance[1]},
                **query_template,
            }
            if curr_instance is not None
            else None
        )

        curr_e = children_e
        curr_query = children_query
