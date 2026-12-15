from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microunit import construct_tax_units, tax_unit_construction


def _person_fixture(**overrides):
    n = max((len(value) for value in overrides.values()), default=1)
    defaults = {
        "PH_SEQ": np.ones(n, dtype=int),
        "A_LINENO": np.arange(1, n + 1, dtype=int),
        "A_AGE": np.zeros(n, dtype=int),
        "A_MARITL": np.full(n, 7, dtype=int),
        "A_SPOUSE": np.zeros(n, dtype=int),
        "PECOHAB": np.full(n, -1, dtype=int),
        "PEPAR1": np.full(n, -1, dtype=int),
        "PEPAR2": np.full(n, -1, dtype=int),
        "A_EXPRRP": np.full(n, 14, dtype=int),
        "A_ENRLW": np.zeros(n, dtype=int),
        "A_FTPT": np.zeros(n, dtype=int),
        "A_HSCOL": np.zeros(n, dtype=int),
        "WSAL_VAL": np.zeros(n, dtype=float),
        "SEMP_VAL": np.zeros(n, dtype=float),
        "FRSE_VAL": np.zeros(n, dtype=float),
        "INT_VAL": np.zeros(n, dtype=float),
        "DIV_VAL": np.zeros(n, dtype=float),
        "RNT_VAL": np.zeros(n, dtype=float),
        "CAP_VAL": np.zeros(n, dtype=float),
        "UC_VAL": np.zeros(n, dtype=float),
        "OI_VAL": np.zeros(n, dtype=float),
        "ANN_VAL": np.zeros(n, dtype=float),
        "PNSN_VAL": np.zeros(n, dtype=float),
        "PTOTVAL": np.zeros(n, dtype=float),
        "SS_VAL": np.zeros(n, dtype=float),
        "PEDISDRS": np.zeros(n, dtype=int),
        "PEDISEAR": np.zeros(n, dtype=int),
        "PEDISEYE": np.zeros(n, dtype=int),
        "PEDISOUT": np.zeros(n, dtype=int),
        "PEDISPHY": np.zeros(n, dtype=int),
        "PEDISREM": np.zeros(n, dtype=int),
    }
    defaults.update(overrides)
    return pd.DataFrame(defaults)


def _decoded_roles(assignments: pd.DataFrame) -> list[str]:
    return [value.decode() for value in assignments["tax_unit_role_input"].tolist()]


def _decoded_statuses(tax_unit: pd.DataFrame) -> list[str]:
    return [value.decode() for value in tax_unit["filing_status_input"].tolist()]


def test_construct_tax_units_keeps_married_couple_and_child_together():
    person = _person_fixture(
        A_AGE=[40, 38, 8],
        A_MARITL=[1, 1, 7],
        A_SPOUSE=[2, 1, 0],
        A_EXPRRP=[1, 4, 5],
        PEPAR1=[-1, -1, 1],
        PEPAR2=[-1, -1, 2],
        WSAL_VAL=[60_000, 20_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 1
    assert _decoded_roles(assignments) == ["HEAD", "SPOUSE", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["JOINT"]


def test_construct_tax_units_claims_low_income_full_time_student():
    person = _person_fixture(
        A_AGE=[45, 20],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
        A_ENRLW=[0, 1],
        A_FTPT=[0, 1],
        WSAL_VAL=[70_000, 3_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 1
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_claims_enrolled_young_adult_student():
    person = _person_fixture(
        A_AGE=[45, 21],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
        A_ENRLW=[0, 1],
        A_FTPT=[0, 2],
        A_HSCOL=[0, 2],
        WSAL_VAL=[70_000, 12_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 1
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_claims_low_income_nonstudent_adult_child():
    # The unmarried parent pays $34,000 of $36,000 and files as HOH
    # with the low-income child as a dependent.
    person = _person_fixture(
        A_AGE=[45, 22],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
        A_ENRLW=[0, 0],
        A_FTPT=[0, 0],
        WSAL_VAL=[70_000, 2_000],
        PTOTVAL=[70_000, 2_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 1
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_claims_zero_income_nonstudent_young_adult_child():
    # The parent covers the dependent child's full $35,000 and files as HOH.
    person = _person_fixture(
        A_AGE=[45, 22],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
        A_ENRLW=[0, 0],
        A_FTPT=[0, 0],
        WSAL_VAL=[70_000, 0],
        PTOTVAL=[70_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 1
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_leaves_high_income_adult_child_independent():
    person = _person_fixture(
        A_AGE=[45, 22],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
        WSAL_VAL=[70_000, 10_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 2
    assert _decoded_roles(assignments) == ["HEAD", "HEAD"]
    assert sorted(_decoded_statuses(tax_unit)) == ["SINGLE", "SINGLE"]


def test_construct_tax_units_assigns_child_to_higher_income_separated_parent():
    person = _person_fixture(
        A_AGE=[40, 38, 10],
        A_MARITL=[6, 6, 7],
        A_EXPRRP=[1, 13, 5],
        PEPAR1=[-1, -1, 1],
        PEPAR2=[-1, -1, 2],
        WSAL_VAL=[50_000, 20_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 2
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "DEPENDENT"]
    child_unit = assignments.loc[2, "TAX_ID"]
    assert child_unit == assignments.loc[0, "TAX_ID"]
    assert sorted(_decoded_statuses(tax_unit)) == ["HEAD_OF_HOUSEHOLD", "SEPARATE"]


@pytest.mark.parametrize(
    ("marital_status", "expected"),
    [
        # The head pays all $30,000 of the parent's support. A separated
        # head still files separately because the parent isn't their child.
        pytest.param(6, "SEPARATE", id="separated"),
        # A divorced head can file as HOH with just the dependent parent.
        pytest.param(5, "HEAD_OF_HOUSEHOLD", id="divorced"),
    ],
)
def test_filing_status_with_dependent_parent(marital_status, expected):
    person = _person_fixture(
        A_AGE=[50, 80],
        A_MARITL=[marital_status, 7],
        A_EXPRRP=[1, 8],
        PEPAR1=[2, -1],
        WSAL_VAL=[60_000, 0],
        PTOTVAL=[60_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == [expected]


def test_separated_head_with_dependent_adult_child_by_pointer():
    # The separated parent pays all $30,000 of the 26-year-old's support.
    # PEPAR2 identifies the dependent as their child, so they file as HOH.
    person = _person_fixture(
        A_AGE=[26, 55],
        A_MARITL=[7, 6],
        A_EXPRRP=[1, 8],
        PEPAR2=[2, -1],
        WSAL_VAL=[0, 60_000],
        PTOTVAL=[0, 60_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


@pytest.mark.parametrize(
    ("relationship", "expected"),
    [
        # The 10-year-old grandchild is a dependent, but code 7 alone
        # leaves the separated grandparent filing separately.
        pytest.param(7, "SEPARATE", id="grandchild"),
        # Code 5 identifies the reference person's own child, so the
        # separated head can file as HOH without a parent pointer.
        pytest.param(5, "HEAD_OF_HOUSEHOLD", id="own-child"),
        # Code 11 also establishes a child relationship for HOH.
        pytest.param(11, "HEAD_OF_HOUSEHOLD", id="foster-child"),
    ],
)
def test_separated_reference_person_without_parent_pointer(relationship, expected):
    person = _person_fixture(
        A_AGE=[55, 10],
        A_MARITL=[6, 7],
        A_EXPRRP=[1, relationship],
        WSAL_VAL=[60_000, 0],
        PTOTVAL=[60_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == [expected]


def test_separated_head_claiming_reference_person_and_their_child():
    # The head pays all $20,000 per person. Code 5 describes the younger
    # sibling's relationship to the reference person, so the head files separately.
    person = _person_fixture(
        A_AGE=[55, 32, 12],
        A_MARITL=[7, 6, 7],
        A_EXPRRP=[1, 5, 5],
        PEPAR1=[-1, 1, -1],
        WSAL_VAL=[0, 60_000, 0],
        PTOTVAL=[0, 60_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["DEPENDENT", "HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["SEPARATE"]


def test_filing_parent_claims_both_children_before_grandparent():
    # The grandparent pays $104,900/$174,900 of the 30-year-old's support.
    # Only the 32-year-old can claim the two children as a parent and file
    # as HOH with them. The grandparent files as HOH with the 30-year-old.
    income = [104_900, 0, 70_000, 0, 0]
    person = _person_fixture(
        A_AGE=[53, 30, 32, 8, 6],
        A_EXPRRP=[1, 5, 10, 7, 7],
        PEPAR1=[-1, 1, -1, 2, 2],
        PEPAR2=[-1, -1, -1, 3, 3],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2, 2, 2]
    assert _decoded_roles(assignments) == [
        "HEAD",
        "DEPENDENT",
        "HEAD",
        "DEPENDENT",
        "DEPENDENT",
    ]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"] * 2


def test_filing_parent_claims_baby_of_dependent_reference_person():
    # The 40-year-old pays $42,000/$65,000 of the reference person's support
    # and claims them. The baby's other parent, 23, claims the baby and files
    # as HOH even though the grandparent now heads the reference unit.
    income = [0, 42_000, 23_000, 0]
    person = _person_fixture(
        A_AGE=[21, 40, 23, 0],
        A_EXPRRP=[1, 8, 12, 5],
        PEPAR1=[2, -1, -1, 1],
        PEPAR2=[-1, -1, -1, 3],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2, 2]
    assert _decoded_roles(assignments) == ["DEPENDENT", "HEAD", "HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"] * 2


@pytest.mark.parametrize(
    ("age", "student", "income"),
    [
        # The sibling pays $65,000/$105,000 of the 44-year-old's support.
        # The 39-year-old is the only filing parent and files as HOH with
        # the 13-year-old or the full-time student under 24.
        pytest.param(13, 0, [0, 65_000, 40_000, 0], id="minor"),
        pytest.param(20, 1, [0, 65_000, 40_000, 0], id="student"),
        # The 44-year-old initially wins on income but the sibling pays
        # $14,000 * 65/68 of their $18,000 support. The student must move
        # to the 39-year-old's HOH unit when the first parent is claimed.
        pytest.param(
            20, 1, [4_000, 65_000, 3_000, 0], id="student-parent-claimed-later"
        ),
    ],
)
def test_filing_parent_claims_child_before_sibling(age, student, income):
    person = _person_fixture(
        A_AGE=[44, 23, 39, age],
        A_EXPRRP=[1, 5, 12, 5],
        PEPAR1=[-1, 1, -1, 1],
        PEPAR2=[-1, -1, -1, 3],
        A_ENRLW=[0, 0, 0, student],
        A_FTPT=[0, 0, 0, student],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2, 2]
    assert _decoded_roles(assignments) == ["DEPENDENT", "HEAD", "HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"] * 2


def test_filing_parent_as_spouse_claims_child_before_grandparent():
    # The grandparent covers 60% of the 30-year-old's support. The child's
    # other parent is the spouse on the joint return, so the child joins it.
    income = [60_000, 0, 25_000, 15_000, 0]
    person = _person_fixture(
        A_AGE=[60, 30, 40, 32, 8],
        A_EXPRRP=[1, 5, 12, 12, 7],
        A_MARITL=[7, 7, 1, 1, 7],
        A_SPOUSE=[0, 0, 4, 3, 0],
        PEPAR1=[-1, 1, -1, -1, 4],
        PEPAR2=[-1, -1, -1, -1, 2],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2, 2, 2]
    assert _decoded_roles(assignments) == [
        "HEAD",
        "DEPENDENT",
        "HEAD",
        "SPOUSE",
        "DEPENDENT",
    ]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "JOINT"]


def test_filing_teen_parent_precedes_reference_unit():
    # The teen pays $6,000 of a $66,000 / 3 = $22,000 share, under half.
    # The grandparent claims the teen as a qualifying child, and the baby
    # follows the dependent teen into the same head-of-household unit.
    person = _person_fixture(
        A_AGE=[40, 0, 17],
        A_EXPRRP=[1, 7, 5],
        PEPAR1=[-1, 3, -1],
        WSAL_VAL=[60_000, 0, 6_000],
        PTOTVAL=[60_000, 0, 6_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_filing_teen_parent_as_other_relative_precedes_reference_unit():
    # The teen still pays only $6,000 of $22,000, but code 10 requires
    # gross income below $5,050. The teen files as HOH with the baby.
    person = _person_fixture(
        A_AGE=[40, 0, 17],
        A_EXPRRP=[1, 7, 10],
        PEPAR1=[-1, 3, -1],
        WSAL_VAL=[60_000, 0, 6_000],
        PTOTVAL=[60_000, 0, 6_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 2]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["SINGLE", "HEAD_OF_HOUSEHOLD"]


def test_child_follows_only_dependent_parent_to_grandparent():
    # The grandparent pays all $20,000 per person. With no other parent
    # present, the 10-year-old follows the dependent parent into the HOH unit.
    person = _person_fixture(
        A_AGE=[60, 30, 10],
        A_EXPRRP=[1, 5, 7],
        PEPAR1=[-1, 1, 2],
        WSAL_VAL=[60_000, 0, 0],
        PTOTVAL=[60_000, 0, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_sibling_claims_supported_adult_with_filing_parent():
    # At 30 the sibling fails the child age test. The reference person pays
    # $20,000 of their $30,000 support and claims them. The parent files single.
    person = _person_fixture(
        A_AGE=[35, 60, 30],
        A_EXPRRP=[1, 8, 9],
        PEPAR1=[2, -1, 2],
        WSAL_VAL=[60_000, 30_000, 0],
        PTOTVAL=[60_000, 30_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 1]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE"]


def test_construct_tax_units_can_roll_child_of_claimed_adult_up_to_grandparent():
    person = _person_fixture(
        A_AGE=[70, 22, 4],
        A_EXPRRP=[1, 5, 7],
        PEPAR1=[-1, 1, 2],
        A_ENRLW=[0, 1, 0],
        A_FTPT=[0, 1, 0],
        WSAL_VAL=[40_000, 2_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].nunique() == 1
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_handles_nonconsecutive_person_index():
    person = _person_fixture(
        A_AGE=[40, 10],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
        WSAL_VAL=[50_000, 0],
    )
    person.index = [10, 20]

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments.index.tolist() == [10, 20]
    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_handles_duplicate_person_index_labels():
    person = _person_fixture(
        PH_SEQ=[1, 2],
        A_LINENO=[1, 1],
        A_AGE=[40, 30],
        A_EXPRRP=[1, 1],
        WSAL_VAL=[50_000, 45_000],
    )
    person.index = [0, 0]

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments.index.tolist() == [0, 0]
    assert assignments["TAX_ID"].tolist() == [1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD"]
    assert sorted(_decoded_statuses(tax_unit)) == ["SINGLE", "SINGLE"]


def test_construct_tax_units_preserves_original_order_for_interleaved_households():
    person = _person_fixture(
        PH_SEQ=[1, 2, 1, 2],
        A_LINENO=[1, 1, 2, 2],
        A_AGE=[40, 32, 8, 29],
        A_EXPRRP=[1, 1, 5, 13],
        PEPAR1=[-1, -1, 1, -1],
        WSAL_VAL=[50_000, 45_000, 0, 35_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 1, 3]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "DEPENDENT", "HEAD"]
    assert sorted(_decoded_statuses(tax_unit)) == [
        "HEAD_OF_HOUSEHOLD",
        "SINGLE",
        "SINGLE",
    ]


def test_construct_tax_units_allows_missing_optional_evidence_columns():
    person = _person_fixture(
        A_AGE=[40, 10],
        A_EXPRRP=[1, 5],
        PEPAR1=[-1, 1],
    ).drop(
        columns=[
            "A_ENRLW",
            "A_FTPT",
            "A_HSCOL",
            "PTOTVAL",
            "PEDISDRS",
            "PEDISEAR",
            "PEDISEYE",
            "PEDISOUT",
            "PEDISPHY",
            "PEDISREM",
        ]
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_collapses_transitive_adult_claim_chains():
    person = _person_fixture(
        A_AGE=[46, 69, 43],
        A_MARITL=[5, 5, 7],
        A_EXPRRP=[1, 10, 12],
        PEPAR1=[-1, -1, 2],
        WSAL_VAL=[0, 0, 0],
        SEMP_VAL=[120_000, 0, 0],
        A_ENRLW=[0, 0, 0],
        A_FTPT=[0, 0, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 3]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "HEAD"]
    assert sorted(_decoded_statuses(tax_unit)) == ["SINGLE", "SINGLE", "SINGLE"]


def test_construct_tax_units_prevents_mutual_adult_claim_cycles():
    person = _person_fixture(
        A_AGE=[39, 75, 42],
        A_MARITL=[7, 5, 7],
        A_EXPRRP=[1, 8, 13],
        PEPAR1=[2, -1, -1],
        PECOHAB=[3, -1, 1],
        WSAL_VAL=[0, 0, 40_000],
        INT_VAL=[13, 3, 3],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 3]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "HEAD"]
    assert sorted(_decoded_statuses(tax_unit)) == ["SINGLE", "SINGLE", "SINGLE"]


def test_construct_tax_units_claims_adult_child_and_their_children():
    # The grandparent is the sole earner and files as HOH with both
    # the adult child and the grandchild as dependents.
    person = _person_fixture(
        A_AGE=[70, 42, 11],
        A_EXPRRP=[1, 5, 7],
        PEPAR1=[-1, 1, 2],
        WSAL_VAL=[23_000, 0, 0],
        PTOTVAL=[23_000, 0, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


@pytest.mark.parametrize(
    ("age", "relationship", "student", "income"),
    [
        # At 17 the grandchild pays $8,000 of $68,000 / 2 = $34,000,
        # under half, so the grandparent claims them and files as HOH.
        pytest.param(17, 7, 0, [60_000, 8_000], id="minor-grandchild"),
        # At 18 the same $8,000 is below $17,000. The grandchild's
        # initial single unit therefore joins the grandparent's HOH unit.
        pytest.param(18, 7, 0, [60_000, 8_000], id="adult-grandchild"),
        # The full-time student is under 24 and pays $9,000 of $29,500
        # ($59,000 / 2), under half, so the sibling claims them as HOH.
        pytest.param(20, 9, 1, [50_000, 9_000], id="student-sibling"),
        # 2 * 2 * $8,000 = $32,000. Exactly half counts, so the
        # grandparent claims the grandchild and files as HOH.
        pytest.param(18, 7, 0, [24_000, 8_000], id="exact-half"),
    ],
)
def test_reference_claims_qualifying_child_without_resident_parent(
    age, relationship, student, income
):
    person = _person_fixture(
        A_AGE=[60, age],
        A_EXPRRP=[1, relationship],
        A_ENRLW=[0, student],
        A_FTPT=[0, student],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


@pytest.mark.parametrize(
    ("age", "relationship", "income"),
    [
        # The grandchild's $40,000 covers the full $70,000 / 2 = $35,000
        # share, so the grandchild and grandparent each file alone.
        pytest.param(18, 7, [30_000, 40_000], id="self-supporting-grandchild"),
        # $6,000 is under half of $66,000 / 2 = $33,000, but code 10
        # still requires gross income below $5,050. Both file alone.
        pytest.param(17, 10, [60_000, 6_000], id="other-relative"),
    ],
)
def test_reference_does_not_claim_ineligible_relative_without_resident_parent(
    age, relationship, income
):
    person = _person_fixture(
        A_AGE=[60, age],
        A_EXPRRP=[1, relationship],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["SINGLE", "SINGLE"]


@pytest.mark.parametrize(
    ("benefit", "unit", "role"),
    [
        ("SSI_VAL", 1, "DEPENDENT"),
        ("PAW_VAL", 1, "DEPENDENT"),
        ("SS_VAL", 2, "HEAD"),
    ],
)
def test_grandchild_support_without_resident_parent(benefit, unit, role):
    # Half of the grandchild's equal share is $13,164 / 4 = $3,291.
    person = _person_fixture(
        A_AGE=[60, 16],
        A_EXPRRP=[1, 7],
        WSAL_VAL=[1_680, 0],
        PTOTVAL=[1_680, 11_484],
        **{benefit: [0, 11_484]},
    )

    assignments, _ = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, unit]
    assert _decoded_roles(assignments) == ["HEAD", role]


def test_grandchild_support_with_both_social_security_and_ssi():
    # Social Security alone covers more than half of $58,572 / 4.
    person = _person_fixture(
        A_AGE=[60, 16, 12, 10],
        A_EXPRRP=[1, 7, 7, 7],
        WSAL_VAL=[36_012, 0, 0, 0],
        SS_VAL=[0, 11_280, 0, 0],
        SSI_VAL=[0, 11_280, 0, 0],
        PTOTVAL=[36_012, 22_560, 0, 0],
    )

    assignments, _ = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "DEPENDENT", "DEPENDENT"]


def test_construct_tax_units_claims_older_grandchild_without_parent_pointer():
    # No resident parent and no gross income. The grandchild joins the
    # head and spouse as a dependent on their joint return.
    person = _person_fixture(
        A_AGE=[64, 58, 16],
        A_MARITL=[1, 1, 7],
        A_SPOUSE=[2, 1, 0],
        A_EXPRRP=[1, 4, 7],
        WSAL_VAL=[0, 9_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "SPOUSE", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["JOINT"]


def test_construct_tax_units_claims_younger_grandchild_without_parent_pointer():
    person = _person_fixture(
        A_AGE=[64, 58, 12],
        A_MARITL=[1, 1, 7],
        A_SPOUSE=[2, 1, 0],
        A_EXPRRP=[1, 4, 7],
        WSAL_VAL=[0, 9_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "SPOUSE", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["JOINT"]


def test_construct_tax_units_claims_under15_nonrelative_without_parent_pointer():
    person = _person_fixture(
        A_AGE=[40, 12],
        A_EXPRRP=[1, 14],
        WSAL_VAL=[50_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["SINGLE"]


@pytest.mark.parametrize(
    ("social_security", "pension"),
    [(9_000, 0), (0, 5_049)],
)
def test_construct_tax_units_claims_supported_mother(social_security, pension):
    # The child covers $25,500 of $34,500 or $27,475.50 of $32,524.50.
    # Mom is below $5,050 gross, so she is dependent and the child files as HOH.
    person = _person_fixture(
        A_AGE=[50, 80],
        A_EXPRRP=[1, 8],
        WSAL_VAL=[60_000, 0],
        SS_VAL=[0, social_security],
        PNSN_VAL=[0, pension],
        PTOTVAL=[60_000, social_security + pension],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


@pytest.mark.parametrize(
    ("social_security", "pension"),
    [(40_000, 0), (0, 6_000), (0, 5_050)],
)
def test_construct_tax_units_leaves_self_supporting_or_high_gross_income_mother_independent(
    social_security, pension
):
    # Mom pays $40,000 of $50,000 herself or has at least $5,050 gross.
    # Both are heads of separate single units.
    person = _person_fixture(
        A_AGE=[50, 80],
        A_EXPRRP=[1, 8],
        WSAL_VAL=[60_000, 0],
        SS_VAL=[0, social_security],
        PNSN_VAL=[0, pension],
        PTOTVAL=[60_000, social_security + pension],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["SINGLE", "SINGLE"]


def test_construct_tax_units_redirects_claims_when_reference_mother_is_dependent():
    # The child pays all $20,000 per person. Mom and the grandchild without
    # pointers are dependents in the child's head-of-household unit.
    person = _person_fixture(
        A_AGE=[80, 50, 16],
        A_EXPRRP=[1, 5, 7],
        PEPAR1=[-1, 1, -1],
        WSAL_VAL=[0, 60_000, 0],
        PTOTVAL=[0, 60_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["DEPENDENT", "HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_recognizes_parent_by_pointer_outside_reference_family():
    # The boarder's parent has no income. The boarder pays all $30,000 of
    # support and files as HOH with a related dependent. The host files single.
    person = _person_fixture(
        A_AGE=[35, 50, 80],
        A_EXPRRP=[2, 12, 12],
        PEPAR2=[-1, 3, -1],
        WSAL_VAL=[100_000, 60_000, 0],
        PTOTVAL=[100_000, 60_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 2]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "DEPENDENT"]
    assert assignments["is_related_to_head_or_spouse"].tolist() == [True] * 3
    assert _decoded_statuses(tax_unit) == ["SINGLE", "HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_claims_both_married_parents_through_one_pointer():
    # Each spouse gets $7,500 against $25,000 of support. The child pays
    # $17,500 * 60/67.5 for each, so both are dependents of the unmarried head.
    person = _person_fixture(
        A_AGE=[50, 80, 77],
        A_MARITL=[7, 1, 1],
        A_SPOUSE=[0, 3, 2],
        A_EXPRRP=[1, 8, 12],
        PEPAR1=[2, -1, -1],
        WSAL_VAL=[60_000, 0, 0],
        SS_VAL=[0, 15_000, 0],
        PTOTVAL=[60_000, 15_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


@pytest.mark.parametrize(("wages", "social_security"), [(8_000, 0), (0, 24_000)])
def test_construct_tax_units_keeps_married_parents_together_if_either_test_fails(
    wages, social_security
):
    # $8,000 exceeds the gross limit. With $24,000 SS the child pays only
    # $16,000 * 60/72 of $28,000 each. Parents stay joint and the child single.
    person = _person_fixture(
        A_AGE=[50, 80, 77],
        A_MARITL=[7, 1, 1],
        A_SPOUSE=[0, 3, 2],
        A_EXPRRP=[1, 8, 12],
        PEPAR1=[2, -1, -1],
        WSAL_VAL=[60_000, 0, wages],
        SS_VAL=[0, 0, social_security],
        PTOTVAL=[60_000, 0, wages + social_security],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 2]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "SPOUSE"]
    assert _decoded_statuses(tax_unit) == ["SINGLE", "JOINT"]


def test_construct_tax_units_claims_adult_relatives_but_excludes_unrelated_adults():
    # The head covers $15,000 each for a sibling, niece and foster child and
    # files as HOH. The roommate and boarder head separate single units.
    person = _person_fixture(
        A_AGE=[50, 45, 25, 24, 45, 60],
        A_EXPRRP=[1, 9, 10, 11, 13, 14],
        WSAL_VAL=[60_000, 0, 0, 0, 0, 0],
        PTOTVAL=[60_000, 0, 0, 0, 0, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1, 1, 2, 3]
    assert _decoded_roles(assignments) == [
        "HEAD",
        "DEPENDENT",
        "DEPENDENT",
        "DEPENDENT",
        "HEAD",
        "HEAD",
    ]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE", "SINGLE"]


def test_construct_tax_units_excludes_roommate_income_from_support():
    # The parent pays the dependent child's full $20,000 and files as HOH.
    # The roommate's $200,000 belongs to a separate single unit.
    person = _person_fixture(
        A_AGE=[50, 25, 35],
        A_EXPRRP=[1, 5, 13],
        PEPAR1=[-1, 1, -1],
        WSAL_VAL=[40_000, 0, 200_000],
        PTOTVAL=[40_000, 0, 200_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE"]


def test_construct_tax_units_does_not_claim_parent_supported_equally_by_siblings():
    # Each sibling pays exactly $10,000 of $20,000. All three head single units.
    person = _person_fixture(
        A_AGE=[50, 52, 80],
        A_EXPRRP=[1, 9, 8],
        PEPAR1=[3, 3, -1],
        WSAL_VAL=[30_000, 30_000, 0],
        PTOTVAL=[30_000, 30_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 2, 3]
    assert _decoded_roles(assignments) == ["HEAD"] * 3
    assert _decoded_statuses(tax_unit) == ["SINGLE"] * 3


def test_construct_tax_units_joint_filers_claim_spouses_adult_child():
    # The head and spouse jointly pay all $20,000 for the spouse's adult
    # child by pointer, so they file jointly with one dependent.
    person = _person_fixture(
        A_AGE=[50, 52, 26],
        A_MARITL=[1, 1, 7],
        A_SPOUSE=[2, 1, 0],
        A_EXPRRP=[1, 4, 12],
        PEPAR2=[-1, -1, 2],
        WSAL_VAL=[30_000, 30_000, 0],
        PTOTVAL=[30_000, 30_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "SPOUSE", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["JOINT"]


def test_construct_tax_units_rolls_older_teens_up_with_dependent_mother():
    # The grandparent pays all $15,000 for Mom. Both teens follow her into
    # that HOH unit as dependents, even with a nonrelative code for one.
    person = _person_fixture(
        A_AGE=[70, 42, 16, 17],
        A_EXPRRP=[1, 5, 7, 14],
        PEPAR1=[-1, 1, 2, 2],
        WSAL_VAL=[60_000, 0, 0, 0],
        PTOTVAL=[60_000, 0, 0, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD"] + ["DEPENDENT"] * 3
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_claimed_student_cannot_claim_a_relative():
    # The student is a qualifying child despite $60,000 earnings. Only the
    # student could support the other parent, who therefore stays single.
    person = _person_fixture(
        A_AGE=[50, 21, 48],
        A_EXPRRP=[1, 5, 12],
        PEPAR1=[-1, 1, -1],
        PEPAR2=[-1, 3, -1],
        A_ENRLW=[0, 1, 0],
        A_FTPT=[0, 1, 0],
        WSAL_VAL=[10_000, 60_000, 0],
        PTOTVAL=[10_000, 60_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE"]


def test_construct_tax_units_older_minor_fallback_by_relationship():
    # _family_support_inputs connects lines 1–4, excluding the unrelated teen.
    # Family income is $60,000 + 2 × $5,050 = $70,100, or $17,525 each for four.
    # Line 3 pays $5,050, below half ($8,762.50). Line 4 hits the income limit.
    income = [60_000, 0, 5_050, 5_050, 0]
    person = _person_fixture(
        A_AGE=[60, 17, 16, 16, 15],
        A_EXPRRP=[1, 7, 7, 10, 14],
        PEPAR1=[-1, 99, -1, -1, -1],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1, 2, 3]
    assert _decoded_roles(assignments) == [
        "HEAD",
        "DEPENDENT",
        "DEPENDENT",
        "HEAD",
        "HEAD",
    ]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE", "SINGLE"]


def test_construct_tax_units_transfers_adult_child_and_minor_with_their_parent():
    # The student qualifies as a child despite $6,000 gross. The grandparent
    # pays $14,000 * 50/56 for Mom and files as HOH with all three dependents.
    person = _person_fixture(
        A_AGE=[70, 42, 20, 17],
        A_EXPRRP=[1, 5, 7, 7],
        PEPAR1=[-1, 1, 2, 2],
        A_ENRLW=[0, 0, 1, 0],
        A_FTPT=[0, 0, 1, 0],
        WSAL_VAL=[50_000, 0, 6_000, 0],
        PTOTVAL=[50_000, 0, 6_000, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD"] + ["DEPENDENT"] * 3
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_transfers_child_of_dependent_teen_parent():
    # The 17-year-old and her child both follow the pointer chain to the
    # only adult, who files as HOH with two dependents.
    person = _person_fixture(
        A_AGE=[40, 0, 17],
        A_EXPRRP=[1, 14, 5],
        PEPAR1=[-1, 3, 1],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_construct_tax_units_redirects_adult_claim_to_surviving_reference_unit():
    # The earner pays all $20,000 each for their mother and her sibling.
    # The reference mother moves to the earner's HOH unit along with the sibling.
    person = _person_fixture(
        A_AGE=[75, 80, 50],
        A_EXPRRP=[9, 1, 5],
        PEPAR1=[-1, -1, 2],
        WSAL_VAL=[0, 0, 60_000],
        PTOTVAL=[0, 0, 60_000],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 1]
    assert _decoded_roles(assignments) == ["DEPENDENT", "DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_census_documented_claims_under15_without_parent_pointer_to_main_unit():
    person = _person_fixture(
        A_AGE=[40, 12],
        A_EXPRRP=[1, 14],
        WSAL_VAL=[50_000, 0],
        PTOTVAL=[50_000, 0],
    )

    assignments, tax_unit = construct_tax_units(
        person,
        year=2024,
        mode="census_documented",
    )

    assert assignments["TAX_ID"].tolist() == [1, 1]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD"]


def test_census_documented_leaves_age15_without_parent_pointer_independent():
    person = _person_fixture(
        A_AGE=[40, 15],
        A_EXPRRP=[1, 14],
        WSAL_VAL=[50_000, 0],
        PTOTVAL=[50_000, 0],
    )

    assignments, tax_unit = construct_tax_units(
        person,
        year=2024,
        mode="census_documented",
    )

    assert assignments["TAX_ID"].tolist() == [1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD"]
    assert sorted(_decoded_statuses(tax_unit)) == ["SINGLE", "SINGLE"]


def test_census_documented_uses_total_money_income_for_split_parents():
    person = _person_fixture(
        A_AGE=[40, 38, 10],
        A_MARITL=[7, 7, 7],
        A_EXPRRP=[1, 13, 5],
        PEPAR1=[-1, -1, 1],
        PEPAR2=[-1, -1, 2],
        WSAL_VAL=[0, 50_000, 0],
        PTOTVAL=[30_000, 20_000, 0],
    )

    assignments, tax_unit = construct_tax_units(
        person,
        year=2024,
        mode="census_documented",
    )

    assert assignments["TAX_ID"].tolist() == [1, 2, 1]
    assert _decoded_roles(assignments) == ["HEAD", "HEAD", "DEPENDENT"]
    assert sorted(_decoded_statuses(tax_unit)) == ["HEAD_OF_HOUSEHOLD", "SINGLE"]


def test_construct_tax_units_rejects_unknown_mode():
    person = _person_fixture(A_AGE=[40], A_EXPRRP=[1])

    try:
        construct_tax_units(person, year=2024, mode="unknown")
    except ValueError as error:
        assert "Unsupported tax-unit construction mode" in str(error)
    else:
        raise AssertionError("Expected construct_tax_units to reject unknown modes")


@st.composite
def _households(draw):
    n = draw(st.integers(1, 7))
    lines = list(range(1, n + 1))
    ages = [draw(st.integers(18, 90))] + [
        draw(st.sampled_from([0, 12, 15, 17, 18, 21, 25, 42, 60, 80]))
        for _ in lines[1:]
    ]
    codes = [draw(st.sampled_from([1, 2]))] + [
        draw(st.integers(5, 14)) for _ in lines[1:]
    ]
    spouses = [0] * n
    marital = [7] * n
    parents = []
    for i, age in enumerate(ages):
        if age >= 18 and not spouses[i]:
            partners = [j for j in range(i + 1, n) if ages[j] >= 18 and not spouses[j]]
            if partners and draw(st.booleans()):
                j = draw(st.sampled_from(partners))
                spouses[i], spouses[j] = j + 1, i + 1
                marital[i] = marital[j] = 1
                if i == 0:
                    codes[j] = draw(st.sampled_from([3, 4]))
            else:
                marital[i] = draw(st.sampled_from([7, 4, 5, 6]))
        elif age == 17 and draw(st.booleans()):
            marital[i] = 5

        # An older parent keeps the graph acyclic even after a row shuffle.
        older = [
            j + 1 for j, a in enumerate(ages) if a >= age + 15 and j + 1 != spouses[i]
        ]
        pointers = (
            draw(st.lists(st.sampled_from(older), unique=True, max_size=2))
            if older
            else []
        )
        parents.append((pointers + [-1, -1])[:2])

    def column(strategy):
        return draw(st.lists(strategy, min_size=n, max_size=n))

    wages = column(st.sampled_from([0, 0, 1, 2_000, 5_049, 5_050, 30_000, 60_000]))
    other = column(st.one_of(st.just(0), st.integers(0, 40_000)))
    benefit = st.one_of(st.just(0), st.integers(1, 12_000))
    ssi = column(benefit)
    assistance = column(benefit)
    person = _person_fixture(
        A_AGE=ages,
        A_EXPRRP=codes,
        A_MARITL=marital,
        A_SPOUSE=spouses,
        PEPAR1=[p[0] for p in parents],
        PEPAR2=[p[1] for p in parents],
        WSAL_VAL=wages,
        SSI_VAL=ssi,
        PAW_VAL=assistance,
        PTOTVAL=[sum(values) for values in zip(wages, other, ssi, assistance)],
        A_ENRLW=column(st.integers(0, 1)),
        A_FTPT=[1] * n,
        PEDISPHY=column(st.sampled_from([0, 0, 0, 1])),
    )
    return person, draw(st.permutations(lines)), draw(st.permutations(lines))


def _base_filers(rows):
    filers = {}
    for i, row in rows.items():
        if row.A_AGE < 18 and row.A_MARITL == 7:
            continue
        if not row.A_SPOUSE:
            filers[i] = {i}
        else:
            pair = {i, row.A_SPOUSE}
            head = max(pair, key=lambda j: (j == 1, rows[j].A_AGE, -j))
            filers[head] = pair
    return filers


def _fraction_support(rows, filers):
    # Merge overlapping sets, independently of the production family traversal.
    families = {i: {i} for i in rows}
    income = {i: Fraction(max(0, row.PTOTVAL)) for i, row in rows.items()}
    for i, row in rows.items():
        links = {row.PEPAR1, row.PEPAR2, row.A_SPOUSE}
        if 1 <= row.A_EXPRRP <= 11:
            links.add(1)
        for j in links & rows.keys():
            family = families[i] | families[j]
            for member in family:
                families[member] = family
        if row.A_SPOUSE > i:
            half = (income[i] + income[row.A_SPOUSE]) / 2
            income[i] = income[row.A_SPOUSE] = half

    supported = set()
    self_supporting = set()
    for i, family in families.items():
        total = sum(income[j] for j in family)
        support = total / len(family)
        row = rows[i]
        own_support = max(
            0,
            row.PTOTVAL
            - max(0, getattr(row, "SSI_VAL", 0))
            - max(0, getattr(row, "PAW_VAL", 0)),
        )
        if own_support > support / 2:
            self_supporting.add(i)
        own = min(support, income[i])
        for head, members in filers.items():
            if head not in family or i in members:
                continue
            unit = sum(income[j] for j in members)
            others = total - income[i]
            paid = (support - own) * unit / others if others else 0
            passes = paid > support / 2
            for factor in (1, 2):
                assert (
                    tax_unit_construction._provides_majority_support(
                        float(factor * income[i]),
                        float(factor * unit),
                        float(factor * total),
                        len(family),
                    )
                    == passes
                )
            if passes:
                # (s - own) / (Y - y) <= s / Y, so paid > s/2 requires U > Y/2.
                assert 2 * unit > total
                supported.add((head, i))
    return supported, self_supporting


def _assert_reference_child_claims(rows, result, self_supporting):
    # Line 1 always starts a unit. Follow it to the surviving head.
    reference = result[1][0]
    children = {
        i
        for i, row in rows.items()
        if row.A_EXPRRP in {5, 7, 9, 11}
        and (row.PEDISPHY or row.A_AGE < (24 if row.A_ENRLW else 19))
        and not {row.PEPAR1, row.PEPAR2} & rows.keys()
        and not row.A_SPOUSE
        and i not in self_supporting
        and i != reference
    }
    for i in children:
        assert result[i][:2] == (reference, "DEPENDENT")
    return children


def _assert_adult_claims(rows, filers, result):
    supported, self_supporting = _fraction_support(rows, filers)
    # Settle the old adult qualifying-child test independently, youngest first.
    survivors = set(filers)
    child_claims = {}
    for i in sorted(filers, key=lambda j: (rows[j].A_AGE, j)):
        row = rows[i]
        if row.A_SPOUSE or not (
            row.PEDISPHY or row.A_AGE < (24 if row.A_ENRLW else 19)
        ):
            continue
        parents = {row.PEPAR1, row.PEPAR2}
        choices = [h for h in survivors if filers[h] & parents]
        if choices:
            child_claims[i] = max(
                choices,
                key=lambda h: (
                    sum(rows[j].WSAL_VAL for j in filers[h]),
                    rows[h].A_AGE,
                    -h,
                ),
            )
            survivors.remove(i)

    for i, parent in child_claims.items():
        assert result[i][1] == "DEPENDENT"
        expected_head = result[parent][0]
        if result[parent][1] == "DEPENDENT":
            # The initial winner was claimed later. A parent who still files
            # takes priority over the unit that claimed the first parent.
            for p in (rows[i].PEPAR1, rows[i].PEPAR2):
                if p in result and result[p][1] in {"HEAD", "SPOUSE"}:
                    expected_head = result[p][0]
                    break
        assert result[i][0] == expected_head

    # Check minors and base filers alike. Only the remaining base filers
    # participate in the relative pass.
    reference_children = _assert_reference_child_claims(rows, result, self_supporting)
    survivors.difference_update(reference_children)
    for i in survivors:
        members = filers[i]
        claimant = result[i][0]
        assert claimant in survivors
        assert result[claimant][:2] == (claimant, "HEAD")
        if claimant != i:
            assert all(result[j][:2] == (claimant, "DEPENDENT") for j in members)
        # Only one unit can pass support. Verify both granted and missed claims.
        for h in survivors - {i}:
            related = (
                any({rows[j].PEPAR1, rows[j].PEPAR2} & filers[h] for j in members)
                or any({rows[j].PEPAR1, rows[j].PEPAR2} & members for j in filers[h])
                or (
                    h == result[1][0]
                    and any(rows[j].A_EXPRRP in {5, 7, 8, 9, 10, 11} for j in members)
                )
            )
            eligible = related and all(
                rows[j].WSAL_VAL < 5_050 and (h, j) in supported for j in members
            )
            assert (claimant == h) == eligible


def _by_line(person):
    assignments, units = construct_tax_units(person, year=2024)
    assert assignments.index.equals(person.index)
    ids = assignments["TAX_ID"].tolist()
    roles = _decoded_roles(assignments)
    statuses = dict(zip(units["TAX_ID"], _decoded_statuses(units), strict=True))
    lines = person["A_LINENO"].tolist()
    heads = {
        unit: line for line, unit, role in zip(lines, ids, roles) if role == "HEAD"
    }
    assert roles.count("HEAD") == len(heads) == len(units)
    assert set(ids) == heads.keys() == statuses.keys()
    result = {}
    for line, unit, role, related in zip(
        lines, ids, roles, assignments["is_related_to_head_or_spouse"], strict=True
    ):
        result[line] = (heads[unit], role, related, statuses[unit])
    assert len(result) == len(person)
    for row in person.itertuples():
        claimant, role, _, _ = result[row.A_LINENO]
        assert result[claimant][1] == "HEAD"
        if row.A_SPOUSE:
            assert result[row.A_SPOUSE][0] == claimant
            assert (role, result[row.A_SPOUSE][1]) in {
                ("HEAD", "SPOUSE"),
                ("SPOUSE", "HEAD"),
                ("DEPENDENT", "DEPENDENT"),
            }
    return result


@pytest.mark.parametrize(
    ("overrides", "income", "expected_heads"),
    [
        # Line 2's joint unit wins on income, then line 5 claims the couple.
        # Line 6 stays with parent 1.
        pytest.param(
            dict(
                A_AGE=[46, 42, 18, 18, 60, 18],
                A_MARITL=[7, 1, 1, 1, 1, 7],
                A_SPOUSE=[0, 4, 5, 2, 3, 0],
                PEPAR1=[-1, 5, -1, -1, -1, 1],
                PEPAR2=[-1, -1, -1, -1, -1, 2],
            ),
            [0, 0, 2_000, 1, 0, 0],
            [1, 5, 5, 5, 5, 1],
            id="married-parent-claimed",
        ),
        # Line 4 wins the age tie-break, then line 7 claims that parent.
        # Line 6 stays with parent 1.
        pytest.param(
            dict(
                A_AGE=[33, 0, 0, 42, 60, 18, 21],
                PEPAR1=[-1, -1, -1, -1, -1, 1, 4],
                PEPAR2=[-1, -1, -1, -1, -1, 4, -1],
            ),
            [0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 7, 5, 1, 7],
            id="parent-claimed-as-relative",
        ),
        # Line 6 wins on income, then qualifies as line 1's disabled child.
        # Line 2 stays with parent 4.
        pytest.param(
            dict(
                A_AGE=[57, 17, 0, 60, 60, 42],
                A_MARITL=[7, 5, 7, 7, 7, 7],
                PEPAR1=[-1, 4, -1, -1, -1, 1],
                PEPAR2=[-1, 6, -1, -1, -1, -1],
                PEDISPHY=[0, 0, 0, 0, 0, 1],
            ),
            [0, 0, 0, 0, 0, 1],
            [1, 4, 1, 4, 5, 1],
            id="parent-claimed-as-child",
        ),
    ],
)
def test_child_stays_with_filing_parent_when_first_choice_is_claimed(
    overrides, income, expected_heads
):
    person = _person_fixture(
        A_EXPRRP=[1] + [5] * (len(income) - 1),
        A_FTPT=[1] * len(income),
        WSAL_VAL=income,
        PTOTVAL=income,
        **overrides,
    )
    rows = {row.A_LINENO: row for row in person.itertuples()}
    result = _by_line(person)

    assert [result[i][0] for i in rows] == expected_heads
    _assert_adult_claims(rows, _base_filers(rows), result)


def _assert_qualifying_children_stay_with_filing_parents(rows, result):
    filing_units = {
        line: head
        for line, (head, role, _, _) in result.items()
        if role in {"HEAD", "SPOUSE"}
    }
    for line, row in rows.items():
        head, role, _, _ = result[line]
        if role != "DEPENDENT":
            continue
        # Under _qualifying_relative_claims, married relatives move together.
        if row.A_SPOUSE and result[row.A_SPOUSE][:2] == (head, "DEPENDENT"):
            continue
        student = row.A_ENRLW == 1 and (row.A_FTPT == 1 or row.A_HSCOL in {1, 2})
        disabled = 1 in (
            row.PEDISDRS,
            row.PEDISEAR,
            row.PEDISEYE,
            row.PEDISOUT,
            row.PEDISPHY,
            row.PEDISREM,
        )
        if not (row.A_AGE < 19 or (student and row.A_AGE < 24) or disabled):
            continue
        parent_units = {
            filing_units[p] for p in (row.PEPAR1, row.PEPAR2) if p in filing_units
        }
        if parent_units:
            assert head in parent_units


def _assert_separated_heads_have_dependent_child(rows, filers, result):
    for head, row in rows.items():
        _, role, _, status = result[head]
        if role != "HEAD" or row.A_MARITL != 6 or status != "HEAD_OF_HOUSEHOLD":
            continue
        assert any(
            {dependent.PEPAR1, dependent.PEPAR2} & filers[head]
            or (row.A_EXPRRP in {1, 2} and dependent.A_EXPRRP in {5, 11})
            for line, dependent in rows.items()
            if result[line][:2] == (head, "DEPENDENT")
        )


def _assert_census_documented(person, rows, filers):
    # The generated reference person is always an adult on line 1. Census
    # starts all base filers, then assigns minors by parent income or age.
    heads = {j: head for head, members in filers.items() for j in members}
    roles = {j: "HEAD" if j == h else "SPOUSE" for j, h in heads.items()}
    related = dict.fromkeys(heads, True)

    def score(h):
        return (
            sum(rows[j].PTOTVAL for j in filers[h]),
            sum(rows[j].WSAL_VAL for j in filers[h]),
            rows[h].A_AGE,
            -h,
        )

    for i, row in rows.items():
        if i in heads:
            continue
        parents = {row.PEPAR1, row.PEPAR2} - {-1}
        choices = [h for h in filers if parents & filers[h]]
        heads[i] = (
            max(choices, key=score)
            if choices
            else (1 if not parents and row.A_AGE < 15 else i)
        )
        roles[i] = "HEAD" if i == heads[i] else "DEPENDENT"
        related[i] = (
            bool(choices) or i == heads[i] or row.A_EXPRRP in {5, 7, 8, 9, 10, 11}
        )

    assignments, units = construct_tax_units(
        person, year=2024, mode="census_documented"
    )
    order = list(dict.fromkeys(heads[i] for i in rows))
    assert assignments["TAX_ID"].tolist() == [order.index(heads[i]) + 1 for i in rows]
    assert _decoded_roles(assignments) == [roles[i] for i in rows]
    assert assignments["is_related_to_head_or_spouse"].tolist() == [
        related[i] for i in rows
    ]
    assert units["TAX_ID"].tolist() == list(range(1, len(order) + 1))
    assert _decoded_statuses(units) == [
        "JOINT"
        if rows[h].A_SPOUSE
        else "HEAD_OF_HOUSEHOLD"
        if list(heads.values()).count(h) > 1
        else "SINGLE"
        for h in order
    ]


@settings(max_examples=200, deadline=None, derandomize=True)
@given(_households())
def test_construct_tax_units_household_properties(household):
    person, row_order, relative_order = household
    rows = {row.A_LINENO: row for row in person.itertuples()}
    filers = _base_filers(rows)
    select = tax_unit_construction._qualifying_relative_claims

    def check_order(people, units, reference, year):
        # Check direct claims before any chains are collapsed. Only units
        # surviving the qualifying-child pass can claim a relative.
        claims = select(people, units, reference, year)
        assert set(claims.values()) <= units.keys() - claims.keys()
        order = sorted(
            units, key=lambda k: relative_order.index(units[k].claimant_lines[0])
        )
        shuffled = {k: units[k] for k in order}
        assert select(people, shuffled, reference, year) == claims
        return claims

    with patch.object(
        tax_unit_construction, "_qualifying_relative_claims", check_order
    ):
        result = _by_line(person)
    _assert_census_documented(person, rows, filers)
    _assert_adult_claims(rows, filers, result)
    assert _by_line(person.iloc[[i - 1 for i in row_order]]) == result
    _assert_separated_heads_have_dependent_child(rows, filers, result)
    _assert_qualifying_children_stay_with_filing_parents(rows, result)
