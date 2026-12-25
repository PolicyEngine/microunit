import pandas as pd
import pytest

from microunit import (
    CENSUS_DOCUMENTED_MODE,
    POLICYENGINE_MODE,
    construct_tax_units,
    dependent_gross_income_limit,
    estimate_dependent_gross_income,
)

YEAR = 2024
LIMIT = dependent_gross_income_limit(YEAR)


def _adult_child_role(**interest):
    people = pd.DataFrame(
        {
            "PH_SEQ": 1,
            "A_LINENO": [1, 2],
            "A_AGE": [60, 30],
            "A_MARITL": 7,
            "A_SPOUSE": 0,
            "PEPAR1": [0, 1],
            "PEPAR2": 0,
            "A_EXPRRP": [1, 5],
            "WSAL_VAL": [60_000, 0],
            **{name: [0, value] for name, value in interest.items()},
        }
    )
    assignments, _ = construct_tax_units(people, year=YEAR)
    return assignments.loc[1, "tax_unit_role_input"]


def test_retirement_interest_does_not_disqualify_adult_child():
    assert 100 < LIMIT < 6_100
    assert _adult_child_role(INT_VAL=6_100, TRDINT_VAL=100) == b"DEPENDENT"


@pytest.mark.parametrize("outside", [LIMIT - 0.01, LIMIT, 6_000])
def test_outside_interest_counts_toward_limit(outside):
    expected = b"DEPENDENT" if outside < LIMIT else b"HEAD"
    assert _adult_child_role(TRDINT_VAL=outside) == expected


def test_direct_column_wins_for_entire_table():
    people = pd.DataFrame(
        {
            "TRDINT_VAL": [None, -1, 1.015],
            "INT_VAL": 100,
            "RINT_VAL1": 10,
            "RINT_VAL2": 20,
        }
    )
    assert estimate_dependent_gross_income(people).tolist() == [0, 0, 1.02]


@pytest.mark.parametrize("extra", [{}, {"RINT_VAL1": 6000}, {"RINT_VAL2": 6000}])
def test_incomplete_breakdown_keeps_total(extra):
    assert _adult_child_role(INT_VAL=6_100, **extra) == b"HEAD"


def test_subtract_both_rounded_amounts_and_floor_at_zero():
    people = pd.DataFrame(
        {
            "INT_VAL": [6100, 1, 1.005, 3],
            "RINT_VAL1": [2000, 2, 0.015, -1],
            "RINT_VAL2": [4000, 2, 0.015, None],
            "WSAL_VAL": [0, 10, 0, 0],
        }
    )
    assert estimate_dependent_gross_income(people).tolist() == [100, 10, 0.96, 3]


@pytest.mark.parametrize("mode", [POLICYENGINE_MODE, CENSUS_DOCUMENTED_MODE])
def test_higher_earning_parent_claims_child(mode):
    people = pd.DataFrame(
        {
            "PH_SEQ": 1,
            "A_LINENO": [1, 2, 3],
            "A_AGE": [40, 39, 8],
            "A_MARITL": 7,
            "A_SPOUSE": 0,
            "PEPAR1": [0, 0, 1],
            "PEPAR2": [0, 0, 2],
            "A_EXPRRP": [1, 12, 5],
            "WSAL_VAL": [30_000, 35_000, 0],
            "INT_VAL": [6_000, 0, 0],
            "TRDINT_VAL": 0,
        }
    )
    assignments, _ = construct_tax_units(people, year=YEAR, mode=mode)
    first, second, child = assignments["TAX_ID"]
    assert first != second == child


def test_no_interest_columns():
    assert _adult_child_role() == b"DEPENDENT"
