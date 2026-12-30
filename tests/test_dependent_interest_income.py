import numpy as np
import pandas as pd
import pytest

from microunit import (
    CENSUS_DOCUMENTED_MODE,
    POLICYENGINE_MODE,
    construct_tax_units,
    dependent_gross_income_limit,
    estimate_dependent_gross_income,
)
from microunit.tax_unit_construction import (
    _SUPPORT_INCOME_COLUMN,
    _precompute_tax_unit_inputs,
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
            **{name: [None, value] for name, value in interest.items()},
        }
    )
    assignments, _ = construct_tax_units(people, year=YEAR)
    return assignments.loc[1, "tax_unit_role_input"]


@pytest.mark.parametrize("blank", [None, "", "unknown"])
def test_unreadable_column_uses_total(blank):
    assert _adult_child_role(INT_VAL=8_000, TRDINT_VAL=blank) == b"HEAD"


def test_zero_is_readable():
    assert _adult_child_role(INT_VAL=8_000, TRDINT_VAL=0) == b"DEPENDENT"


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


def _parents():
    return pd.DataFrame(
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


@pytest.mark.parametrize("mode", [POLICYENGINE_MODE, CENSUS_DOCUMENTED_MODE])
def test_higher_earning_parent_claims_child(mode):
    people = _parents()
    # Tie total money income so Census uses claimant income to decide.
    people["PTOTVAL"] = [35_000, 35_000, 0]
    assignments, _ = construct_tax_units(people, year=YEAR, mode=mode)
    first, second, child = assignments["TAX_ID"]
    assert first != second == child


@pytest.mark.parametrize("reported", [True, False])
def test_census_total_includes_retirement_interest(reported):
    people = _parents()
    if reported:
        people["PTOTVAL"] = [36_000, 35_000, 0]
    assignments, _ = construct_tax_units(people, year=YEAR, mode=CENSUS_DOCUMENTED_MODE)
    first, second, child = assignments["TAX_ID"]
    assert second != first == child


@pytest.mark.parametrize(
    ("total", "wages", "winner"),
    [
        pytest.param(6_000, 32_000, 1, id="subtract-both"),
        pytest.param(1_000, 29_000, 0, id="floor"),
        pytest.param(6_000.004, 30_000.003, 0, id="dollar-precision"),
    ],
)
def test_census_claimant_interest(total, wages, winner):
    people = _parents().drop(columns="TRDINT_VAL")
    people["PTOTVAL"] = [35_000, 35_000, 0]
    people["WSAL_VAL"] = [30_000, wages, 0]
    people["INT_VAL"] = [total, 0, 0]
    people["RINT_VAL1"] = [3_000, 0, 0]
    people["RINT_VAL2"] = [3_000, 0, 0]
    assignments, _ = construct_tax_units(people, year=YEAR, mode=CENSUS_DOCUMENTED_MODE)
    units = assignments["TAX_ID"]
    assert units[1 - winner] != units[winner] == units[2]


@pytest.mark.parametrize("reported", [30_000, None, "absent"])
def test_student_support_counts_retirement_interest(reported):
    people = pd.DataFrame(
        {
            "PH_SEQ": 1,
            "A_LINENO": [1, 2],
            "A_AGE": [50, 20],
            "A_MARITL": 7,
            "A_SPOUSE": 0,
            "PEPAR1": 0,
            "PEPAR2": 0,
            "A_EXPRRP": [1, 5],
            "A_ENRLW": [0, 1],
            "A_FTPT": [0, 1],
            "WSAL_VAL": [20_000, 0],
            "INT_VAL": [0, 30_000],
            "TRDINT_VAL": 0,
        }
    )
    if reported != "absent":
        people["PTOTVAL"] = [20_000, reported]
    assignments, _ = construct_tax_units(people, year=YEAR)
    assert assignments["TAX_ID"].nunique() == 2


@pytest.mark.parametrize("total, expected", [(None, 2000), (10, 2000), (25, 2500)])
def test_support_keeps_outside_interest_without_double_counting(total, expected):
    people = pd.DataFrame({"TRDINT_VAL": [20]})
    if total is not None:
        people["INT_VAL"] = total
    inputs = _precompute_tax_unit_inputs(people, POLICYENGINE_MODE)
    # Both pooled and own support are stored in half-cents.
    assert inputs.loc[0, _SUPPORT_INCOME_COLUMN] == (2 * expected, 2 * expected)


@pytest.mark.parametrize("mode", [POLICYENGINE_MODE, CENSUS_DOCUMENTED_MODE])
def test_dropping_matching_totals_preserves_units(mode):
    rng = np.random.default_rng(814)
    people = pd.concat([_parents()] * 250, ignore_index=True)
    people["PH_SEQ"] = np.repeat(np.arange(1, 251), 3)
    people.loc[people["A_LINENO"] == 3, "A_AGE"] = rng.choice([8, 20], 250)
    # Some students live with a reference person without parent pointers.
    people.loc[people["A_AGE"] == 20, ["PEPAR1", "PEPAR2"]] = 0
    people["A_ENRLW"] = people["A_FTPT"] = (people["A_AGE"] == 20).astype(int)
    people["WSAL_VAL"] = rng.integers(0, 50_000, len(people))
    people["TRDINT_VAL"] = rng.integers(0, 5_000, len(people))
    people["INT_VAL"] = people["TRDINT_VAL"] + rng.integers(0, 30_000, len(people))
    estimated, _ = construct_tax_units(people, year=YEAR, mode=mode)
    people["PTOTVAL"] = people["WSAL_VAL"] + people["INT_VAL"]
    reported, _ = construct_tax_units(people, year=YEAR, mode=mode)
    pd.testing.assert_series_equal(estimated["TAX_ID"], reported["TAX_ID"])


def test_no_interest_columns():
    assert _adult_child_role() == b"DEPENDENT"


def test_blank_outside_interest_uses_both_retirement_columns():
    people = pd.DataFrame(
        {"TRDINT_VAL": [None], "INT_VAL": 6100, "RINT_VAL1": 2000, "RINT_VAL2": 4000}
    )
    assert estimate_dependent_gross_income(people).tolist() == [100]


def test_estimated_money_income_restores_both_retirement_columns():
    people = _parents().drop(columns="TRDINT_VAL")
    people["RINT_VAL1"] = [3000, 0, 0]
    people["RINT_VAL2"] = [3000, 0, 0]
    inputs = _precompute_tax_unit_inputs(people.copy(), POLICYENGINE_MODE)
    assert inputs.loc[0, _SUPPORT_INCOME_COLUMN] == (36_000 * 200, 36_000 * 200)
    assignments, _ = construct_tax_units(people, year=YEAR, mode=CENSUS_DOCUMENTED_MODE)
    first, second, child = assignments["TAX_ID"]
    assert second != first == child


def test_census_blank_outside_interest_uses_total_to_break_tie():
    people = _parents()
    people["TRDINT_VAL"] = None
    people["PTOTVAL"] = [36_000, 36_000, 0]
    assignments, _ = construct_tax_units(people, year=YEAR, mode=CENSUS_DOCUMENTED_MODE)
    first, second, child = assignments["TAX_ID"]
    assert second != first == child
