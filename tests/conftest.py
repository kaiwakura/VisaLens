"""Small synthetic fixtures. They exercise logic only; no model is trained or evaluated on
synthetic data outside the tests."""

from __future__ import annotations

import pandas as pd
import pytest

COUNT_COLS = [
    "new_employment_approval",
    "new_employment_denial",
    "new_concurrent_approval",
    "new_concurrent_denial",
    "change_of_employer_approval",
    "change_of_employer_denial",
    "continuation_approval",
    "continuation_denial",
    "change_same_employer_approval",
    "change_same_employer_denial",
    "amended_approval",
    "amended_denial",
]


def hub_row(
    entity: str,
    year: int,
    new_emp: int = 0,
    cont: int = 0,
    denial: int = 0,
    tax_id: str = "1234",
    state: str = "WA",
    naics2: str | None = "54",
) -> dict:
    row = dict.fromkeys(COUNT_COLS, 0)
    row.update(
        new_employment_approval=new_emp, new_employment_denial=denial, continuation_approval=cont
    )
    row.update(
        entity_id=entity,
        employer_key=entity,
        employer_name=entity,
        fiscal_year=year,
        tax_id=tax_id,
        state=state,
        city="SEATTLE",
        naics2=naics2,
    )
    row["initial_approval"] = new_emp
    row["initial_denial"] = denial
    row["continuing_approval"] = cont
    row["continuing_denial"] = 0
    return row


@pytest.fixture
def small_hub() -> pd.DataFrame:
    rows = [
        # ACME files every year
        *[hub_row("ACME", y, new_emp=5 + y - 2014, cont=10) for y in range(2014, 2021)],
        # BETA files in 2014-2016 then stops (continuing only afterwards)
        *[hub_row("BETA", y, new_emp=2, denial=1) for y in (2014, 2015, 2016)],
        hub_row("BETA", 2018, cont=3),
        # GAMMA appears once in 2019
        hub_row("GAMMA", 2019, new_emp=1, naics2=None),
    ]
    return pd.DataFrame(rows)
