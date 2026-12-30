import os
from fractions import Fraction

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
        "SPOUSE_DEATH_YEAR": np.zeros(n, dtype=int),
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
    # $120,000 / 3 = $40,000 per person. Line 1 supports line 2 (code 10).
    # That mark cannot establish kinship with line 2's child, line 3.
    person = _person_fixture(
        A_AGE=[46, 69, 43],
        A_MARITL=[5, 5, 7],
        A_EXPRRP=[1, 10, 12],
        PEPAR1=[-1, -1, 2],
        WSAL_VAL=[0, 0, 0],
        SEMP_VAL=[120_000, 0, 0],
        PTOTVAL=[120_000, 0, 0],
        A_ENRLW=[0, 0, 0],
        A_FTPT=[0, 0, 0],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE"]


def test_construct_tax_units_prevents_mutual_adult_claim_cycles():
    # The partner is a separate family. Line 1 pays $8 - $3 = $5 > $4
    # for line 2. Line 2 cannot pay a majority for line 1.
    person = _person_fixture(
        A_AGE=[39, 75, 42],
        A_MARITL=[7, 5, 7],
        A_EXPRRP=[1, 8, 13],
        PEPAR1=[2, -1, -1],
        PECOHAB=[3, -1, 1],
        WSAL_VAL=[0, 0, 40_000],
        INT_VAL=[13, 3, 3],
        PTOTVAL=[13, 3, 40_003],
    )

    assignments, tax_unit = construct_tax_units(person, year=2024)

    assert assignments["TAX_ID"].tolist() == [1, 1, 2]
    assert _decoded_roles(assignments) == ["HEAD", "DEPENDENT", "HEAD"]
    assert _decoded_statuses(tax_unit) == ["HEAD_OF_HOUSEHOLD", "SINGLE"]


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
    # The grandparent pays all $60,000 / 4 = $15,000 for Mom. Both teens
    # (16 and 17 < 19 and < 70) are grandchildren by pointer, even with code 14.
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
    # $0 / 3 = $0, so no one pays a majority. Both 0 and 17 are under 19
    # and younger than 40. The pointers 2 -> 3 -> 1 establish kinship.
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


def test_only_final_reference_unit_claims_relatives_by_code():
    # $102,000 / 5 = $20,400 each. Line 4 pays ($20,400 - $2,000)
    # * $60,000 / $100,000 = $11,040 > $10,200 for their own parent.
    # The other parent keeps line 1 and pays only $20,400 * $40,000
    # / $102,000 = $8,000 for line 5. Line 4 cannot use line 5's code.
    for parent, other, expected in [
        (2, 3, [3, 4, 3, 4, 5]),
        (3, 2, [2, 2, 4, 4, 5]),
    ]:
        person = _person_fixture(
            A_AGE=[18, 42, 42, 25, 60],
            A_EXPRRP=[1, 8, 8, 9, 10],
            PEPAR1=[parent, -1, -1, parent, -1],
            PEPAR2=[other, -1, -1, -1, -1],
            WSAL_VAL=[0, 2_000, 2_000, 60_000, 0],
            PTOTVAL=[0, 2_000, 2_000, 60_000, 0],
        )
        person.loc[person.A_LINENO == other, ["PEPAR1", "PTOTVAL"]] = [5, 40_000]
        result = _by_line(person)
        assert [result[i][0] for i in person.A_LINENO] == expected


def test_grandchild_follows_dependent_teen_to_nonreference_grandparent():
    # Line 2 claims their child 3. Line 4 supplies $0 <= $22,500 / 2 and
    # line 1 wins the child claim by AGI ($60,000 > $30,000). A sibling's
    # grandchild counts under 152(c), so both heads qualify for HOH.
    income = [60_000, 30_000, 0, 0]
    person = _person_fixture(
        A_AGE=[40, 45, 16, 1],
        A_EXPRRP=[1, 9, 10, 10],
        PEPAR1=[-1, -1, 2, 3],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 2, 1]
    assert (result[1][3], result[2][3]) == ("HEAD_OF_HOUSEHOLD", "HEAD_OF_HOUSEHOLD")


def test_sibling_follows_shared_dependent_parent_outside_reference_family():
    # R4. Line 1 is outside the family. Line 2 pays all $80,000 / 3
    # for their mother ($0 < $5,050). Lines 2 and 4 both point to her,
    # so line 4 qualifies as a younger sibling (12 < 19 and < 25).
    income = [50_000, 80_000, 0, 0]
    person = _person_fixture(
        A_AGE=[40, 25, 55, 12],
        A_EXPRRP=[1, 12, 12, 12],
        PEPAR1=[-1, 3, -1, 3],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 2, 2]
    assert all(result[i][2] for i in person.A_LINENO)
    assert (result[1][3], result[2][3]) == ("SINGLE", "HEAD_OF_HOUSEHOLD")


@pytest.mark.parametrize("marital", [7, 5])
def test_child_can_follow_second_dependent_parent(marital):
    # Line 1 pays ($91,000 / 5 - $1,000) * 60 / 90 = $11,466.67 > $9,100
    # for line 2. Code 10 gives no kinship for line 4. Line 3 qualifies by
    # disability and 4 -> 3 -> 5 makes the 17-year-old a grandchild of 5.
    income = [60_000, 1_000, 0, 0, 30_000]
    person = _person_fixture(
        A_AGE=[65, 42, 38, 17, 65],
        A_EXPRRP=[1, 10, 12, 12, 12],
        A_MARITL=[7, 7, 7, marital, 7],
        PEPAR1=[-1, -1, 5, 2, -1],
        PEPAR2=[-1, -1, -1, 3, -1],
        PEDISPHY=[0, 0, 1, 0, 0],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 1, 5, 5, 5]
    rows = {r.A_LINENO: r for r in person.itertuples()}
    _assert_household_claims(rows, _base_filers(rows), result)


@pytest.mark.parametrize(("wages", "head"), [(0, 2), (5_050, 4)])
def test_nonstudent_sibling_follows_only_as_a_qualifying_relative(wages, head):
    # As in R4, line 2 pays $80,000 / 3 for Mom. At 22, the younger
    # sibling fails the age test. With $0 gross, line 2 pays all $80,000 / 3
    # for the sibling too. At $5,050 the strict income test fails.
    income = [50_000, 80_000, 0, wages]
    person = _person_fixture(
        A_AGE=[40, 25, 55, 22],
        A_EXPRRP=[1, 12, 12, 12],
        PEPAR1=[-1, 3, -1, 3],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 2, head]
    assert result[4][2]
    rows = {r.A_LINENO: r for r in person.itertuples()}
    _assert_household_claims(rows, _base_filers(rows), result)


@pytest.mark.parametrize("code", [5, 7, 8, 9, 11, 10])
@pytest.mark.parametrize("wages", [30_000, 6_000])
def test_kinship_by_dependent_parents_reference_code(code, wages):
    # The reference person pays $20,000 > $15,000 for line 2 even at the
    # higher wages. Line 3 pays $30,000 > $90,000 / 6 or $6,000 <= $66,000 / 6.
    # Code 10 alone cannot extend kinship to line 3 at either income.
    income = [60_000, 0, wages]
    person = _person_fixture(
        A_AGE=[35 if code == 8 else 75, 55 if code == 8 else 35, 16],
        A_EXPRRP=[1, code, 12],
        PEPAR1=[-1, -1, 2],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert result[2][:2] == (1, "DEPENDENT")
    assert result[3][:3] == (
        (3, "HEAD", True) if wages == 30_000 or code == 10 else (1, "DEPENDENT", True)
    )


@pytest.mark.parametrize(
    ("wages", "total", "disabled", "head"),
    [
        (0, 0, 0, 2),
        (6_000, 6_000, 0, 4),
        (0, 40_000, 0, 4),
        (6_000, 6_000, 1, 2),
    ],
)
def test_older_student_follows_dependent_parent_only_if_relative_or_disabled(
    wages, total, disabled, head
):
    # A 21-year-old student is older than the 20-year-old sibling. At $0
    # line 2 pays all $80,000 / 3. At $6,000 gross the student fails the
    # $5,050 limit. At $40,000 total they cover all $120,000 / 3 themselves.
    # In every case line 2 pays $80,000 / 3 for Mom, above even $40,000 / 2.
    # Permanent disability waives the age comparison and the income tests.
    person = _person_fixture(
        A_AGE=[40, 20, 55, 21],
        A_EXPRRP=[1, 12, 12, 12],
        PEPAR1=[-1, 3, -1, 3],
        A_ENRLW=[0, 0, 0, 1],
        A_FTPT=[0, 0, 0, 1],
        PEDISPHY=[0, 0, 0, disabled],
        WSAL_VAL=[50_000, 80_000, 0, wages],
        PTOTVAL=[50_000, 80_000, 0, total],
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 2, head]
    assert result[4][2]


@pytest.mark.parametrize(
    ("age", "marital", "code", "wages"),
    [
        (17, 7, 7, 6_000),
        (17, 5, 7, 6_000),
        (14, 7, 10, 0),
        (14, 7, 10, 5_050),
        (14, 7, 12, 0),
        (15, 7, 10, 0),
        (18, 7, 7, 6_000),
    ],
)
def test_stepsibling_qualifies_after_both_parents_are_claimed(
    age, marital, code, wages
):
    # Lines 3 and 4 are married, making 2 and 5 stepsiblings. Line 2 pays
    # $16,000 > $13,600 per parent even at the highest income. Line 5 pays
    # at most $6,000 <= $136,000 / 10, and $80,000 beats $50,000 for code 7.
    # Code 12 leaves line 1 outside the family and line 5 pays $0 of $20,000.
    income = [50_000, 80_000, 0, 0, wages]
    person = _person_fixture(
        A_AGE=[60, 25, 54, 54, age],
        A_EXPRRP=[1, 12, 12, 12, code],
        A_MARITL=[7, 7, 1, 1, marital],
        A_SPOUSE=[0, 0, 4, 3, 0],
        PEPAR1=[-1, 3, -1, -1, 4],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 2, 2, 2]
    assert result[5][2] and result[2][3] == "HEAD_OF_HOUSEHOLD"


@pytest.mark.parametrize(
    ("age", "disabled_parent", "wages", "head"),
    [(16, 0, 6_000, 4), (20, 0, 6_000, 4), (18, 1, 6_000, 4), (2, 0, 0, 2)],
)
def test_dependent_of_claimed_parent_must_qualify_for_final_head(
    age, disabled_parent, wages, head
):
    # $106,000 / 4 = $26,500 each. Line 2 pays $26,500 * 100 / 106
    # = $25,000 > $13,250 for lines 1 and 3 apiece. Line 4's code 10
    # cannot establish qualifying-child status and $6,000 exceeds $5,050.
    # Line 3 is line 2's aunt or uncle through line 1. Line 4 is a cousin,
    # so only (H) can apply. In R2 at age 2, $0 < $5,050 and line 2 pays the
    # entire $100,000 / 4 = $25,000 share.
    income = [0, 100_000, 0, wages]
    person = _person_fixture(
        A_AGE=[55, 33, 48, age],
        PEDISPHY=[0, 0, disabled_parent, 0],
        A_ENRLW=[0, 0, 0, int(age == 20)],
        A_FTPT=[0, 0, 0, int(age == 20)],
        A_EXPRRP=[1, 5, 9, 10],
        PEPAR1=[-1, 1, -1, 3],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [2, 2, 2, head]


def test_older_student_cannot_be_younger_siblings_qualifying_child():
    # $6,000 <= $56,000 / 4 = $14,000, but 20 > 18 and $6,000 >= $5,050.
    income = [50_000, 6_000]
    person = _person_fixture(
        A_AGE=[18, 20],
        A_EXPRRP=[1, 9],
        A_ENRLW=[0, 1],
        A_FTPT=[0, 1],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2]
    assert [result[i][3] for i in person.A_LINENO] == ["SINGLE", "SINGLE"]


def test_other_relative_aged_sixteen_needs_majority_support():
    # $4,500 < $5,050, but line 1 pays $16,500 / 2 - $4,500 = $3,750,
    # short of the $4,125 half-support mark.
    income = [12_000, 4_500]
    person = _person_fixture(
        A_AGE=[45, 16],
        A_EXPRRP=[1, 10],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2]


@pytest.mark.parametrize(
    ("age", "code", "wages", "status"),
    [
        # $6,000 <= $66,000 / 4 = $16,500. A grandchild or foster child
        # qualifies the head for HOH only.
        (18, 7, 6_000, "HEAD_OF_HOUSEHOLD"),
        (18, 11, 6_000, "HEAD_OF_HOUSEHOLD"),
        # $0 < $5,050 and line 1 pays all $60,000 / 2 = $30,000.
        # An adult son or daughter counts as a dependent child here.
        (26, 5, 0, "SURVIVING_SPOUSE"),
    ],
)
def test_surviving_spouse_requires_dependent_son_daughter_or_stepchild(
    age, code, wages, status
):
    income = [60_000, wages]
    person = _person_fixture(
        A_AGE=[60, age],
        A_MARITL=[4, 7],
        SPOUSE_DEATH_YEAR=[2023, 0],
        A_EXPRRP=[1, code],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert result[2][:2] == (1, "DEPENDENT")
    assert result[1][3] == status


def test_both_claimed_parents_related_through_one_pointer():
    # Line 1 is outside the family. Line 2 pays all $60,000 / 3 = $20,000
    # for each spouse. Both earn $0 < $5,050, and line 4 is a stepparent.
    income = [50_000, 60_000, 0, 0]
    person = _person_fixture(
        A_AGE=[45, 40, 65, 66],
        A_MARITL=[7, 7, 1, 1],
        A_EXPRRP=[2, 12, 12, 12],
        A_SPOUSE=[0, 0, 4, 3],
        PEPAR1=[-1, 3, -1, -1],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 2, 2]
    assert all(result[i][2] for i in person.A_LINENO)


def test_married_pair_stays_joint_when_one_spouse_has_resident_parent_and_child_age():
    # Line 1 pays ($120,000 / 4) * 90 / 120 = $22,500 > $15,000 each.
    # Both spouses earn $0, but line 4 is 18 < 19 with parent 2 at home.
    income = [90_000, 30_000, 0, 0]
    person = _person_fixture(
        A_AGE=[55, 50, 26, 18],
        A_MARITL=[7, 7, 1, 1],
        A_EXPRRP=[1, 12, 5, 10],
        A_SPOUSE=[0, 0, 4, 3],
        PEPAR1=[-1, -1, 1, 2],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2, 3, 3]
    assert result[3][3] == "JOINT"


@pytest.mark.parametrize("benefit", ["SSI_VAL", "PAW_VAL"])
def test_family_support_includes_benefits_with_or_without_ptotval(benefit):
    # Half support is ($18,000 + $7,000 + $4,000) / 4 = $7,250.
    # The grandchild provides $7,000. Omitting the benefit gives only $6,250.
    person = _person_fixture(
        A_AGE=[60, 17],
        A_EXPRRP=[1, 7],
        WSAL_VAL=[18_000, 7_000],
        PTOTVAL=[18_000, 11_000],
        **{benefit: [0, 4_000]},
    )

    for frame in (person, person.drop(columns="PTOTVAL")):
        result = _by_line(frame)
        assert [result[i][0] for i in frame.A_LINENO] == [1, 1]
        assert result[1][3] == "HEAD_OF_HOUSEHOLD"


def test_fractional_dollar_support_at_exactly_half():
    # ($8,601.60 + $2,867.20) / 2 = $5,734.40. Line 1 pays
    # $5,734.40 - $2,867.20 = $2,867.20, exactly half, below a majority.
    income = [8_601.60, 2_867.20]
    person = _person_fixture(
        A_AGE=[50, 78],
        A_EXPRRP=[1, 8],
        WSAL_VAL=income,
        PTOTVAL=income,
    )

    result = _by_line(person)
    assert [result[i][0] for i in person.A_LINENO] == [1, 2]


@pytest.mark.parametrize("column", ["SSI_VAL", "PAW_VAL", "PTOTVAL"])
def test_duplicate_support_columns_are_checked_only_where_used(column):
    # One adult with $1,000 + $0 in benefits and no dependents files single.
    # Census ignores both benefit columns. PolicyEngine needs unique inputs.
    person = _person_fixture(
        A_AGE=[40], A_EXPRRP=[1], PTOTVAL=[1_000], SSI_VAL=[0], PAW_VAL=[0]
    )
    duplicate = pd.concat([person, person[[column]]], axis=1)
    if column != "PTOTVAL":
        assignments, units = construct_tax_units(
            duplicate, year=2024, mode="census_documented"
        )
        assert _decoded_roles(assignments) == ["HEAD"]
        assert _decoded_statuses(units) == ["SINGLE"]

    with pytest.raises(ValueError, match=column):
        construct_tax_units(duplicate, year=2024)


# Run the same examples in CI. During a sweep, let --hypothesis-seed pick
# each run's examples. Never replay failures saved by another run.
_PROPERTY_SETTINGS = settings(
    deadline=None,
    database=None,
    derandomize=os.environ.get("MICROUNIT_HYPOTHESIS_SWEEP") != "1",
)


@settings(_PROPERTY_SETTINGS, max_examples=100)
@given(st.integers(1, 5_049))
def test_support_ties_are_invariant_to_scaling(cents):
    # At 3x and x, each share is 2x and the claimant pays exactly x.
    # Scaling by 100 keeps the relative below $5,050. The same tie passes
    # the qualifying-child test and fails the qualifying-relative test.
    # Check all four households in one batch.
    income = [
        amount * scale / 100 for scale in (1, 100) for amount in (3 * cents, cents) * 2
    ]
    person = _person_fixture(
        PH_SEQ=[1, 1, 2, 2, 3, 3, 4, 4],
        A_LINENO=[1, 2] * 4,
        A_AGE=[50, 78, 50, 18] * 2,
        A_EXPRRP=[1, 8, 1, 7] * 2,
        WSAL_VAL=income,
        PTOTVAL=income,
    )
    results = _by_household(person)
    assert [results[i][2][0] for i in range(1, 5)] == [2, 1, 2, 1]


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

        # Age makes the pointer subgraph acyclic. Codes can still create cycles.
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
        SPOUSE_DEATH_YEAR=column(st.sampled_from([0, 2021, 2022, 2023, 2024])),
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
            head = max(
                pair, key=lambda j: (rows[j].A_EXPRRP in {1, 2}, rows[j].A_AGE, -j)
            )
            filers[head] = pair
    return filers


def _fraction_support(rows, filers, links):
    # Merge overlapping sets, independently of the production family traversal.
    # Virtual relatives can connect a family but receive no share of its income.
    families = {i: {i} for i in rows}
    for i, j in links:
        family = families.get(i, {i}) | families.get(j, {j})
        for member in family:
            families[member] = family
    income = {i: Fraction(max(0, row.PTOTVAL)) for i, row in rows.items()}
    for i, row in rows.items():
        if row.A_SPOUSE > i:
            half = (income[i] + income[row.A_SPOUSE]) / 2
            income[i] = income[row.A_SPOUSE] = half

    supported = set()
    self_supporting = set()
    for i in rows:
        family = families[i] & rows.keys()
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
            for factor in (2, 200):
                assert (
                    tax_unit_construction._provides_majority_support(
                        int(factor * income[i]),
                        int(factor * unit),
                        int(factor * total),
                        len(family),
                    )
                    == passes
                )
            if passes:
                # (s - own) / (Y - y) <= s / Y, so paid > s/2 requires U > Y/2.
                assert 2 * unit > total
                supported.add((head, i))
    return supported, self_supporting


def _disabled(row):
    # Wages are the only earnings in these synthetic 2024 households.
    return row.PEDISPHY == 1 and row.WSAL_VAL <= 18_600


def _child_age(row):
    # The synthetic rows use A_FTPT=1 and PEDISPHY as the only disability flag.
    return _disabled(row) or row.A_AGE < (24 if row.A_ENRLW else 19)


def _compose(*relations):
    # Pairs are (filer, relative). Concatenating child, child gives grandchildren.
    pairs = relations[0]
    for edges in relations[1:]:
        pairs = {(a, c) for a, b in pairs for j, c in edges if j == b}
    return pairs


def _inverse(pairs):
    return {(b, a) for a, b in pairs}


def _closure(edges):
    paths = edges.copy()
    while new := _compose(paths, edges) - paths:
        paths.update(new)
    return paths


def _relationship_sets(children, spouses, foster):
    """Classify ordered pairs by relation algebra, independent of production."""
    parents = _inverse(children)
    siblings = {(a, b) for a, b in _compose(parents, children) if a != b}
    # Seed 4041 has only three distinct people on 3–2–7–2, short of four.
    step = {
        (a, b)
        for p, q in spouses
        for i, a in children
        if i == p
        for j, b in children
        if j == q and len({a, p, q, b}) == 4
    }
    down = _closure(children)
    up = _inverse(down)
    # A foster placement starts at its own claimant. It makes nobody the
    # descendant of that claimant's parent or sibling.
    descendants = down | foster | _compose(foster, down) | _compose(spouses, down)
    qc = descendants | siblings | step | _compose(siblings | step, down)

    # 152(d)(2)(A)-(G) restricts the sibling's descendants to one generation.
    qr = descendants | siblings | step | up | _compose(parents, spouses)
    qr |= _compose(siblings, children) | _compose(parents, siblings)
    qr |= _compose(children, spouses) | _compose(spouses, parents)
    qr |= _compose(siblings, spouses) | _compose(spouses, siblings)
    # (H) requires two distinct descendants of a shared ancestor before
    # substituting a spouse. In seed 3693, 6 pays $20,000 / 4 > $2,500
    # for spouse 5, who shares that ancestor independently of the marriage.
    cousins = {(a, b) for a, b in _compose(up, down) if a != b}
    household = cousins | _compose(cousins, spouses) | _compose(spouses, cousins)
    return qc, qr, household


def _oracle_kinship(rows, reference):
    # The generated spouses are mutual. Pointers go to older people, so
    # cycles can only arise after introducing the reference codes.
    spouses = {(i, row.A_SPOUSE) for i, row in rows.items() if row.A_SPOUSE}
    pointers = {
        (p, i) for i, row in rows.items() for p in (row.PEPAR1, row.PEPAR2) if p in rows
    }
    children = pointers.copy()
    foster = set()
    for i, row in rows.items():
        if row.A_EXPRRP == 5:
            children.add((reference, i))
        elif row.A_EXPRRP == 8:
            children.add((i, reference))
        elif row.A_EXPRRP == 9:
            # One shared parent. In seed 26, sibling 4 can claim sibling 3
            # because 0 < 13 and $0 own support equals half of $0.
            children.update({(-reference, reference), (-reference, i)})
        elif row.A_EXPRRP == 11:
            foster.add((reference, i))
    children -= _inverse(_closure(children))
    pointers &= children
    grandchildren = _compose(children, children)
    descendants = _closure(children)
    for i, row in rows.items():
        if (
            row.A_EXPRRP == 7
            and (reference, i) not in grandchildren
            and (i, reference) not in descendants
        ):
            children.update({(reference, -i), (-i, i)})

    qc, qr, household = _relationship_sets(children, spouses, foster)
    connected = _closure(pointers | _inverse(pointers) | spouses)
    # A known path, including through in-laws, displaces the presumption.
    identity = {(x, x) for x in rows.keys() | {v for pair in children for v in pair}}
    spouse = identity | spouses
    down = identity | _closure(children)
    known = _compose(spouse, _inverse(down), spouse, down, spouse)
    for i, row in rows.items():
        if row.A_EXPRRP == 10 and (reference, i) not in known:
            qr.add((reference, i))
    parents = children | _compose(spouses, children)
    links = (
        children
        | spouses
        | foster
        | {(reference, i) for i, row in rows.items() if row.A_EXPRRP == 10}
    )
    return pointers, parents, children, qc, qr, household, links, connected


def _dropped_claims(person):
    """(Claimant head, dependent head) for each claim given up to settle."""
    people = tax_unit_construction._prepare_household_people(
        tax_unit_construction._precompute_tax_unit_inputs(
            person.copy(), "policyengine"
        ),
        1,
    )
    graph = tax_unit_construction.KinshipGraph(people)
    units, _, _ = tax_unit_construction._build_base_tax_units(people, graph)
    rules = tax_unit_construction._DependencyRules(graph, units, 2024)
    rules.settle()
    return {
        (units[c.claimant].claimant_lines[0], units[c.target].claimant_lines[0])
        for c in rules.dropped_claims
    }


def _assert_household_claims(rows, filers, result, dropped=frozenset()):
    # Check the proposed solution as a fixed point. Enumerate all possible
    # claims by the final filers, including against the other filers. There
    # is no search order or dependency-chain resolution in this oracle.
    # Where no fixed point was found, check one without the dropped claims.
    reference = next(i for i, row in rows.items() if row.A_EXPRRP in {1, 2})
    units = filers | {
        i: {i} for i, row in rows.items() if i not in filers and not row.A_SPOUSE
    }
    filing = {h: members for h, members in units.items() if result[h][1] == "HEAD"}
    pointers, parents, children, qc, qr, household, links, connected = _oracle_kinship(
        rows, reference
    )
    supported, self_supporting = _fraction_support(rows, filing, links)
    # The generated AGI components consist entirely of wages. PTOTVAL
    # includes additional income and benefits and is used only for support.
    agi = {h: sum(rows[j].WSAL_VAL for j in members) for h, members in filing.items()}
    ties = {}
    for i, members in units.items():
        row = rows[i]
        eligible = {h: people for h, people in filing.items() if h != i}
        # Both age tests apply to joint protection, before self-support.
        # In seed 18, 0 < 19 but 0 is not younger than 0. The filer pays
        # $9,000 / 3 = $3,000 > $1,500 for each spouse.
        age_kin = {
            (h, x)
            for h, people in eligible.items()
            for x in members
            if _child_age(rows[x])
            and any((a, x) in qc for a in people)
            and (
                _disabled(rows[x]) or any(rows[a].A_AGE > rows[x].A_AGE for a in people)
            )
        }
        if len(members) == 2 and age_kin:
            assert i in filing  # Treat the couple as filing jointly.
            continue

        eligible = {
            h: people
            for h, people in eligible.items()
            if (h, i) not in dropped
            and (
                reference not in members
                or any((a, reference) in connected for a in people)
            )
        }
        # 152(c)(4) compares parents before nonparents, then compares AGI.
        scores = {}
        for h, x in age_kin:
            if h not in eligible:
                continue
            candidates = {(a, x) for a in filing[h]}
            if x not in self_supporting or candidates & pointers:
                scores[h] = (bool(candidates & parents), agi[h])
        if scores:
            tied = {h for h, score in scores.items() if score == max(scores.values())}
            expected = min(tied)
            if len(tied) > 1:
                ties[i] = tied
        else:
            relatives = {
                h
                for h, people in eligible.items()
                if any(
                    (a, x) in qr or (a, x) in household for a in people for x in members
                )
                and all(
                    rows[x].WSAL_VAL < 5_050 and (h, x) in supported for x in members
                )
            }
            assert len(relatives) <= 1
            expected = next(iter(relatives), i)
            if (
                not relatives
                and row.A_AGE < 15
                and reference in eligible
                # Code 5 supplies a resident parent in seed 4329. Paying
                # $3,000 = ($12,000 / 2) / 2 fails strict majority support
                # and the under-15 presumption cannot rescue that claim.
                and not any(x == i and parent in rows for parent, x in children)
                and (row.A_EXPRRP not in {5, 7, 9, 11} or i not in self_supporting)
                and (
                    row.WSAL_VAL < 5_050
                    if row.A_EXPRRP in {5, 7, 8, 9, 10, 11}
                    else row.PEPAR1 == row.PEPAR2 == -1 and not row.A_SPOUSE
                )
            ):
                expected = reference
        for x in members:
            assert result[x][0] == expected, (x, result, scores, expected)
            if expected != i:
                assert result[x][1] == "DEPENDENT"

    for h in filing:
        status = result[h][3]
        if status == "SURVIVING_SPOUSE":
            # Section 2(a) can count a child who isn't a dependent.
            assert rows[h].A_MARITL == 4
            assert rows[h].SPOUSE_DEATH_YEAR in (2022, 2023)
            assert any((h, x) in children for x in rows)
        if rows[h].A_MARITL == 6 and status == "HEAD_OF_HOUSEHOLD":
            assert any(
                (h, x) in children or (h == reference and rows[x].A_EXPRRP == 11)
                for x in rows
                if result[x][:2] == (h, "DEPENDENT")
            )
    return ties


def _by_household(person):
    assignments, units = construct_tax_units(person, year=2024)
    assert assignments.index.equals(person.index)
    ids = assignments["TAX_ID"].tolist()
    roles = _decoded_roles(assignments)
    statuses = dict(zip(units["TAX_ID"], _decoded_statuses(units), strict=True))
    people = list(zip(person.PH_SEQ, person.A_LINENO, strict=True))
    heads = {unit: key for key, unit, role in zip(people, ids, roles) if role == "HEAD"}
    assert roles.count("HEAD") == len(heads) == len(units)
    assert set(ids) == heads.keys() == statuses.keys()
    results = {}
    for (household, line), unit, role, related in zip(
        people, ids, roles, assignments["is_related_to_head_or_spouse"], strict=True
    ):
        assert heads[unit][0] == household
        result = results.setdefault(household, {})
        assert line not in result
        result[line] = (heads[unit][1], role, related, statuses[unit])
    for (household, line), spouse in zip(people, person.A_SPOUSE, strict=True):
        result = results[household]
        claimant, role, _, _ = result[line]
        assert result[claimant][1] == "HEAD"
        if spouse:
            assert result[spouse][0] == claimant
            assert (role, result[spouse][1]) in {
                ("HEAD", "SPOUSE"),
                ("SPOUSE", "HEAD"),
                ("DEPENDENT", "DEPENDENT"),
            }
    return results


def _by_line(person):
    return _by_household(person)[1]


@pytest.mark.parametrize(
    ("overrides", "income", "expected_heads"),
    [
        # Line 2's joint unit wins $1 to $0, then line 5 claims the couple.
        # Only 6 is R's child. Coding the 18-year-old spouses as R's children
        # would protect both pairs from relative claims.
        pytest.param(
            dict(
                A_AGE=[46, 42, 18, 18, 60, 18],
                A_EXPRRP=[1, 12, 12, 12, 12, 5],
                A_MARITL=[7, 1, 1, 1, 1, 7],
                A_SPOUSE=[0, 4, 5, 2, 3, 0],
                PEPAR1=[-1, 5, -1, -1, -1, 1],
                PEPAR2=[-1, -1, -1, -1, -1, 2],
            ),
            [0, 0, 2_000, 1, 0, 0],
            [1, 5, 5, 5, 5, 1],
            id="married-parent-claimed",
        ),
        # Line 4 wins by AGI ($1 vs $0), then 7 pays (31/6 - 1) * 30/30
        # > 31/12 for that parent. Only 5 is outside the family.
        # Lines 2, 3 and 6 are R's children.
        pytest.param(
            dict(
                A_AGE=[33, 0, 0, 42, 60, 18, 21],
                A_EXPRRP=[1, 5, 5, 12, 12, 5, 12],
                PEPAR1=[-1, -1, -1, -1, -1, 1, 4],
                PEPAR2=[-1, -1, -1, -1, -1, 4, -1],
            ),
            [0, 0, 0, 1, 0, 0, 30],
            [1, 1, 1, 7, 5, 1, 7],
            id="parent-claimed-as-relative",
        ),
        # Both {1, 4, 5} and {4, 5, 6} are stable. In the latter, 6 claims
        # child 2 as a parent with $1 AGI, beating every $0 parent claim
        # in the former. Line 6 also supports 1 and claims sibling 3.
        pytest.param(
            dict(
                A_AGE=[57, 17, 0, 60, 60, 42],
                A_EXPRRP=[1, 12, 5, 12, 12, 5],
                A_MARITL=[7, 5, 7, 7, 7, 7],
                PEPAR1=[-1, 4, -1, -1, -1, 1],
                PEPAR2=[-1, 6, -1, -1, -1, -1],
                PEDISPHY=[0, 0, 0, 0, 0, 1],
            ),
            [0, 0, 0, 0, 0, 1],
            [6, 6, 6, 4, 5, 6],
            id="parent-claimed-as-child",
        ),
    ],
)
def test_child_stays_with_filing_parent_when_first_choice_is_claimed(
    overrides, income, expected_heads
):
    person = _person_fixture(
        A_FTPT=[1] * len(income),
        WSAL_VAL=income,
        PTOTVAL=income,
        **overrides,
    )
    rows = {row.A_LINENO: row for row in person.itertuples()}
    result = _by_line(person)

    assert [result[i][0] for i in rows] == expected_heads
    _assert_household_claims(rows, _base_filers(rows), result)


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


def _assert_renumbering(rows, labels, result, actual, ties):
    # Equal-age non-reference spouses can exchange HEAD and SPOUSE labels.
    # Rank tied claimants again using their new head lines.
    heads = {}
    for h, (_, role, _, _) in result.items():
        if role == "HEAD":
            spouse = rows[h].A_SPOUSE
            if (
                spouse
                and rows[h].A_EXPRRP not in {1, 2}
                and rows[h].A_AGE == rows[spouse].A_AGE
            ):
                heads[h] = min(labels[h], labels[spouse])
            else:
                heads[h] = labels[h]
    affected = set()
    for i, (head, role, related, _) in result.items():
        expected = min(heads[j] for j in ties.get(i, {head}))
        if expected != heads[head]:
            affected.update((expected, heads[head]))
        if role != "DEPENDENT":
            role = "HEAD" if expected == labels[i] else "SPOUSE"
        assert actual[labels[i]][:3] == (expected, role, related)
    for i, (_, _, _, status) in result.items():
        h, _, _, actual_status = actual[labels[i]]
        if h not in affected:
            assert actual_status == status


@settings(_PROPERTY_SETTINGS, max_examples=200)
@given(_households())
def test_construct_tax_units_household_properties(household):
    person, row_order, permutation = household
    rows = {row.A_LINENO: row for row in person.itertuples()}
    filers = _base_filers(rows)
    _assert_census_documented(person, rows, filers)

    # Batch the three independent households to exercise the public interface
    # without repeating the DataFrame setup for each permutation.
    labels = dict(zip(rows, permutation, strict=True))
    renamed = person.copy()
    for field in ("A_LINENO", "PEPAR1", "PEPAR2", "A_SPOUSE"):
        renamed[field] = [labels.get(line, line) for line in person[field]]
    shuffled = person.iloc[[i - 1 for i in row_order]]
    batch = pd.concat([person, shuffled, renamed], ignore_index=True)
    batch["PH_SEQ"] = np.repeat([1, 2, 3], len(person))
    results = _by_household(batch)
    dropped = _dropped_claims(person)
    ties = _assert_household_claims(rows, filers, results[1], dropped)
    assert results[2] == results[1]
    # Which of two equally ranked claims to drop can depend on line numbers.
    if not dropped:
        _assert_renumbering(rows, labels, results[1], results[3], ties)


@settings(_PROPERTY_SETTINGS, max_examples=100)
@given(_households())
def test_blank_or_matching_student_answers_preserve_units(household):
    person, _, _ = household
    enrolled = person["A_ENRLW"].eq(1)
    matching = enrolled & (person["A_FTPT"].eq(1) | person["A_HSCOL"].isin([1, 2]))
    for mode in ("policyengine", "census_documented"):
        expected = construct_tax_units(person, year=2024, mode=mode)
        for answers in (pd.NA, matching):
            supplied = person.assign(FULL_TIME_STUDENT_IN_TAX_YEAR=answers)
            actual = construct_tax_units(supplied, year=2024, mode=mode)
            for result, baseline in zip(actual, expected, strict=True):
                pd.testing.assert_frame_equal(result, baseline)
