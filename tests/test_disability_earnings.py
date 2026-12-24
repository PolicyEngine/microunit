"""Earnings limits for the qualifying-child disability exception."""

import pandas as pd
import pytest
from test_kinship_cases import HOH, SINGLE, _person, actual

from microunit import tax_unit_construction as current
from microunit.rule_helpers import substantial_gainful_activity_amount

CLAIMED = ([1, 1], {1: HOH})
OWN_UNIT = ([1, 2], {1: SINGLE, 2: SINGLE})


def _rows(wages, age=45, disabled=True, **kwargs):
    return [
        _person(1, 70, 1, 100_000),
        _person(2, age, 5, wages, [1], disabled=disabled, **kwargs),
    ]


def _actual_in_year(rows, year, mode="policyengine"):
    assignments, units = current.construct_tax_units(
        pd.DataFrame(rows), year=year, mode=mode
    )
    heads = {
        row.TAX_ID: line
        for line, row in enumerate(assignments.itertuples(), 1)
        if row.tax_unit_role_input == b"HEAD"
    }
    return [heads[key] for key in assignments.TAX_ID], {
        heads[u.TAX_ID]: u.filing_status_input.decode() for u in units.itertuples()
    }


@pytest.mark.parametrize(
    "year,limit",
    [(2013, 12480), (2023, 17640), (2024, 18600), (2025, 19440), (2028, 21240)],
)
def test_annual_limit(year, limit):
    assert _actual_in_year(_rows(limit), year) == CLAIMED
    assert _actual_in_year(_rows(limit + 0.01), year) == OWN_UNIT


def test_monthly_amounts():
    assert [substantial_gainful_activity_amount(y) for y in range(2013, 2028)] == [
        1040,
        1070,
        1090,
        1130,
        1170,
        1180,
        1220,
        1260,
        1310,
        1350,
        1470,
        1550,
        1620,
        1690,
        1770,
    ]
    assert substantial_gainful_activity_amount(2028) == 1770
    with pytest.raises(ValueError):
        substantial_gainful_activity_amount(2012)


def test_combined_earnings():
    assert actual(_rows(10_000, SEMP_VAL=5000, FRSE_VAL=3600)) == CLAIMED
    assert actual(_rows(10_000, SEMP_VAL=5000, FRSE_VAL=3600.01)) == OWN_UNIT


def test_loss_cannot_offset_wages():
    assert actual(_rows(20_000, SEMP_VAL=-5000, PTOTVAL=15_000)) == OWN_UNIT


def test_pension_is_excluded():
    assert actual(_rows(10_000, PNSN_VAL=40_000, PTOTVAL=50_000)) == CLAIMED


def test_seeing_difficulty_uses_same_limit():
    assert actual(_rows(25_000, disabled=False, PEDISEYE=1)) == OWN_UNIT
    assert actual(_rows(18_600, disabled=False, PEDISEYE=1)) == CLAIMED


def test_missing_earnings_count_as_zero():
    rows = pd.DataFrame(_rows(None, PTOTVAL=30_000))
    for frame in (rows, rows.drop(columns="WSAL_VAL")):
        assert actual(frame) == CLAIMED
        # A relative claim could produce the same heads and filing statuses.
        assert _child_basis(frame) == "pointer_qc"


@pytest.mark.parametrize("age,student", [(18, False), (23, True)])
def test_ordinary_age_test(age, student):
    assert actual(_rows(30_000, age=age, student=student)) == CLAIMED


def _child_basis(frame):
    people = current._prepare_household_people(
        current._precompute_tax_unit_inputs(frame, current.POLICYENGINE_MODE), 1
    )
    basis = {}
    current._determine_final_assignments_for_household_policyengine(
        people, 2024, basis_by_person=basis
    )
    return basis[people[1].index]


def test_relative_after_failed_disability_test(monkeypatch):
    monkeypatch.setattr(current, "dependent_gross_income_limit", lambda year: 50_000)
    frame = pd.DataFrame(_rows(20_000))
    assert _child_basis(frame) == "graph_qr"


@pytest.mark.parametrize("age", [17, 45])
@pytest.mark.parametrize("year", [2012, 2024])
def test_census_ignores_difficulty(age, year):
    def result(disabled):
        return _actual_in_year(
            _rows(30_000, age=age, disabled=disabled), year, "census_documented"
        )

    assert result(True) == result(False)
