"""Hand-calculated 2024 households for the PolicyEngine kinship rules."""

import decimal
import os
from itertools import accumulate, permutations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microunit import CPSRelationshipCode, construct_tax_units

HOH = "HEAD_OF_HOUSEHOLD"
SINGLE = "SINGLE"
SURVIVING = "SURVIVING_SPOUSE"


def _person(
    line,
    age,
    code,
    wages=0,
    parents=(),
    *,
    marital=7,
    spouse=0,
    student=False,
    disabled=False,
    **overrides,
):
    return {
        "PH_SEQ": 1,
        "A_LINENO": line,
        "A_AGE": age,
        "A_EXPRRP": code,
        "A_MARITL": marital,
        "A_SPOUSE": spouse,
        "PEPAR1": parents[0] if parents else -1,
        "PEPAR2": parents[1] if len(parents) > 1 else -1,
        "A_ENRLW": int(student),
        "A_FTPT": int(student),
        "PEDISPHY": int(disabled),
        "WSAL_VAL": wages,
        "PTOTVAL": wages,
        # Keep widowed heads inside the window for the child tests.
        "SPOUSE_DEATH_YEAR": 2023 if marital == 4 else 0,
        **overrides,
    }


def _grandparents(parents):
    # Both 22-year-olds are students and dependents. Their child's own
    # support is $0. Of the two grandparents, $80,000 beats $30,000.
    return (
        [
            _person(1, 65, 1, 80_000),
            _person(2, 22, 5, 0, [1], student=True),
            _person(3, 22, 12, 0, [5], student=True),
            _person(4, 2, 7, 0, parents),
            _person(5, 60, 12, 30_000),
        ],
        [1, 1, 5, 1, 5],
        {1: HOH, 5: HOH},
    )


def _aunt_or_uncle(age):
    # Line 2 supplies $66,000 / 3 * 60 / 66 = $20,000 > $11,000
    # for their parent. An aunt or uncle with $6,000 fails the $5,050 limit.
    return (
        [
            _person(1, 50, 1),
            _person(2, 30, 5, 60_000, [1]),
            _person(3, age, 9, 6_000),
        ],
        [2, 2, 3],
        {2: HOH, 3: SINGLE},
    )


def _coparents(total2, total3):
    # Sharing a child creates no kinship. Both parents have $2,000 AGI,
    # so line 2 wins the tie even when line 3 has $40,000 total income.
    return (
        [
            _person(1, 18, 1, 0, [2, 3]),
            _person(2, 42, 8, 2_000, PTOTVAL=total2),
            _person(3, 42, 8, 2_000, PTOTVAL=total3),
        ],
        [2, 2, 3],
        {2: HOH, 3: SINGLE},
    )


def _stepsiblings(age, marital, code, wages):
    # Line 2 pays $80,000 / 5 = $16,000 > $13,600 for each spouse
    # (all $80,000 / 4 with code 12). The stepsibling is younger than 25,
    # and 2 * 5 * $6,000 = $60,000 <= $136,000 even at the highest wages.
    # No gross income test applies. Line 2's $80,000 beats line 1's $50,000.
    return (
        [
            _person(1, 60, 1, 50_000),
            _person(2, 25, 12, 80_000, [3]),
            _person(3, 54, 12, marital=1, spouse=4),
            _person(4, 54, 12, marital=1, spouse=3),
            _person(5, age, code, wages, [4], marital=marital),
        ],
        [1, 2, 2, 2, 2],
        {1: SINGLE, 2: HOH},
    )


def _dependent_parent(code):
    # $90,000 / 3 * 60 / 90 = $20,000 > $15,000 for line 2.
    # Line 3 pays $30,000 > $15,000 even where the graph establishes kin.
    return (
        [
            _person(1, 35 if code == 8 else 75, 1, 60_000),
            _person(2, 55 if code == 8 else 35, code),
            _person(3, 16, 12, 30_000, [2]),
        ],
        [1, 1, 3],
        {1: HOH, 3: SINGLE},
    )


def _competing_parents(parent, sibling, other_parent):
    # Both code-8 parents connect to the reference person through pointers.
    # Line 2 has parent priority over sibling 3 and higher AGI than parent 4.
    return [
        _person(1, 18, 1, parents=[4]),
        _person(2, 45, 8, parent),
        _person(3, 25, 9, sibling, [2, 4]),
        _person(4, 50, 8, other_parent),
    ]


CASES = {
    # Line 2 takes line 3 as filing parent. The baby supplies $0 <= $90,000 / 8,
    # and line 1's $60,000 beats line 2's $30,000. The baby is a sibling's
    # grandchild, outside (A)–(G), but qualifies line 1 for HOH under 152(c).
    "A": (
        [
            _person(1, 40, 1, 60_000),
            _person(2, 45, 9, 30_000),
            _person(3, 16, 10, 0, [2]),
            _person(4, 1, 10, 0, [3]),
        ],
        [1, 2, 2, 1],
        {1: HOH, 2: HOH},
    ),
    # Line 1 supplies $91,000 / 5 * 60 / 91 = $12,000 > $9,100 for line 2.
    # The 20-year-old is older than 19 and a qualifying grandchild of 5.
    # Section 152(d)(1)(D) therefore bars a relative claim by line 1.
    "B": (
        [
            _person(1, 19, 1, 60_000, [2]),
            _person(2, 42, 8),
            _person(3, 42, 12, 1_000, [5], disabled=True),
            _person(4, 20, 9, 0, [2, 3], student=True),
            _person(5, 65, 12, 30_000),
        ],
        [1, 1, 5, 5, 5],
        {1: HOH, 5: HOH},
    ),
    "C1": _grandparents([3, 2]),
    "C2": _grandparents([2, 3]),
    "D1": _aunt_or_uncle(18),
    "D2": _aunt_or_uncle(16),
    "D3": _coparents(40_000, 2_000),
    "D4": _coparents(2_000, 40_000),
    # The two disabled adults and the 18-year-old great-grandchild all
    # provide $0 <= $90,000 / 8. Line 1 is outside the family.
    "E1": (
        [
            _person(1, 40, 2, 50_000),
            _person(2, 76, 12, 90_000),
            _person(3, 56, 12, 0, [2], disabled=True),
            _person(4, 37, 12, 0, [3], disabled=True),
            _person(5, 18, 12, 0, [4]),
        ],
        [1, 2, 2, 2, 2],
        {1: SINGLE, 2: HOH},
    ),
    "E2": _stepsiblings(18, 7, 7, 6_000),
    "S1": _stepsiblings(17, 7, 7, 6_000),
    "S2": _stepsiblings(17, 5, 7, 6_000),
    "S3": _stepsiblings(14, 7, 10, 0),
    "S4": _stepsiblings(14, 7, 10, 5_050),
    "S5": _stepsiblings(14, 7, 12, 0),
    "S6": _stepsiblings(15, 7, 10, 0),
    "S7": _stepsiblings(18, 7, 7, 6_000),
    # A qualifying-age grandchild supplies $30,000 > $90,000 / 6.
    "F": (
        [
            _person(1, 65, 1, 60_000),
            _person(2, 38, 5, 0, [1], disabled=True),
            _person(3, 16, 7, 30_000, [2]),
        ],
        [1, 1, 3],
        {1: HOH, 3: SINGLE},
    ),
    **{
        f"P{i}": _dependent_parent(code)
        for i, code in enumerate([5, 7, 8, 9, 11, 10], 1)
    },
    # Line 1 is a dependent. Code 10 gives no kinship to 2 even though
    # $4,500 < $5,050. Code 14 gives none even at $0.
    "G1": (
        [
            _person(1, 18, 1, 0, [2]),
            _person(2, 42, 8, 12_000),
            _person(3, 14, 10, 4_500),
        ],
        [2, 2, 3],
        {2: HOH, 3: SINGLE},
    ),
    "G2": (
        [
            _person(1, 18, 1, 0, [2]),
            _person(2, 42, 8, 60_000),
            _person(3, 12, 14),
        ],
        [2, 2, 3],
        {2: HOH, 3: SINGLE},
    ),
    # The $0 spouses stay joint because 18 < 19 and code 5 links line 3
    # to filer 1. Line 4 heads their return because 21 > 18.
    "H": (
        [
            _person(1, 55, 1, 30_000),
            _person(2, 40, 12, 90_000),
            _person(3, 18, 5, marital=1, spouse=4),
            _person(4, 21, 10, 0, [2], marital=1, spouse=3),
        ],
        [1, 2, 4, 4],
        {1: SINGLE, 2: SINGLE, 4: "JOINT"},
    ),
    # First cousins share grandparent 5. $29,000 * 100 / 145 = $20,000
    # > $14,500. Section 152(d)(2)(H) displaces code 10 and gives no HOH.
    "I": (
        [
            _person(1, 35, 1, 100_000, [2]),
            _person(2, 55, 8, 15_000, [5]),
            _person(3, 58, 10, 15_000, [5]),
            _person(4, 25, 10, 0, [3]),
            _person(5, 78, 10, 15_000),
        ],
        [1, 2, 3, 1, 5],
        {1: SINGLE, 2: SINGLE, 3: SINGLE, 5: SINGLE},
    ),
    # Line 2 pays all $100,000 / 4 for each relative. Parent 1 and aunt
    # or uncle 3 count for HOH. Cousin 4 qualifies only under (H).
    "R2": (
        [
            _person(1, 55, 1),
            _person(2, 33, 5, 100_000, [1]),
            _person(3, 48, 9),
            _person(4, 2, 10, 0, [3]),
        ],
        [2, 2, 2, 2],
        {2: HOH},
    ),
    # Section 2(a) disregards $6,000 >= $5,050 for the son. Line 1 pays
    # $22,000 - $6,000 = $16,000 > $11,000, or $27,000 > $16,500
    # without the grandchild. The grandchild alone would only give HOH.
    "J1": (
        [
            _person(1, 60, 1, 60_000, marital=4),
            _person(2, 26, 5, 6_000, [1]),
            _person(3, 10, 7),
        ],
        [1, 2, 1],
        {1: SURVIVING, 2: SINGLE},
    ),
    "J2": (
        [
            _person(1, 60, 1, 60_000, marital=4),
            _person(2, 26, 5, 6_000, [1]),
        ],
        [1, 2],
        {1: SURVIVING, 2: SINGLE},
    ),
    # Line 2 is the filing parent. A foster relationship with 1 does
    # not affect that pointer. The child provides $0 <= $110,000 / 6.
    "J3": (
        [
            _person(1, 65, 1, 50_000),
            _person(2, 40, 12, 60_000, marital=4),
            _person(3, 10, 11, 0, [2]),
        ],
        [1, 2, 2],
        {1: SINGLE, 2: SURVIVING},
    ),
    # Gross income is 250,020 + 250,010 + 4,970 = 505,000 cents exactly.
    "K": (
        [
            _person(1, 50, 1, 60_000),
            _person(
                2, 78, 8, 2_500.20, SEMP_VAL=2_500.10, FRSE_VAL=49.70, PTOTVAL=5_050
            ),
        ],
        [1, 2],
        {1: SINGLE, 2: SINGLE},
    ),
    # Both parents qualify by disability on the pointer route. For their
    # child, both grandparents are eligible and $100,000 beats $0.
    "M1": (
        [
            _person(1, 18, 1, 0, [2, 3]),
            _person(2, 40, 8, 0, [4], disabled=True),
            _person(3, 42, 8, 6_000, [5], disabled=True),
            _person(4, 65, 10, 100_000),
            _person(5, 68, 10),
        ],
        [4, 4, 5, 4, 5],
        {4: HOH, 5: HOH},
    ),
    # Both cyclic pointers are dropped. Despite $0 incomes, neither
    # minor is related to line 1 or to the other minor.
    "M2": (
        [
            _person(1, 45, 1, 60_000),
            _person(2, 16, 12, 0, [3]),
            _person(3, 17, 12, 0, [2]),
        ],
        [1, 2, 3],
        {1: SINGLE, 2: SINGLE, 3: SINGLE},
    ),
    # Census has one $1,000 filer and no dependents. The caller's
    # support column is unrelated to this mode.
    "L": ([_person(1, 40, 1, 1_000, _tax_unit_support_income=0)], [1], {1: SINGLE}),
    # Line 3 pays $100,000 / 4 > $115,000 / 8 for grandparent 1.
    # Line 4 can claim disabled sibling 2, who provides $8,000 < $115,000 / 8.
    # With 1 and 2 both dependent, neither can claim either filer.
    "1": (
        [
            _person(1, 65, 1),
            _person(2, 40, 5, 8_000, [1], disabled=True),
            _person(3, 17, 7, 100_000, [2]),
            _person(4, 38, 5, 7_000, disabled=True),
        ],
        [3, 4, 3, 4],
        {3: HOH, 4: HOH},
    ),
    # Parent 5 files and can claim line 4 despite the child's $100,000.
    # Line 4 cannot then claim grandparent 2, who files and claims 3.
    "2": (
        [
            _person(1, 17, 2),
            _person(2, 42, 12),
            _person(3, 18, 12, 8_000, [2]),
            _person(4, 1, 12, parents=[3, 5], INT_VAL=100_000, PTOTVAL=100_000),
            _person(5, 14, 12, 6_000),
        ],
        [1, 2, 2, 5, 5],
        {1: SINGLE, 2: HOH, 5: HOH},
    ),
    # A reference person stays protected without a pointer path, whether
    # the reference person or the would-be claimant files jointly.
    "3a": (
        [
            _person(1, 65, 1, marital=1, spouse=2),
            _person(2, 64, 4, marital=1, spouse=1),
            _person(3, 35, 5, 60_000),
        ],
        [1, 1, 3],
        {1: "JOINT", 3: SINGLE},
    ),
    "3b": (
        [
            _person(1, 70, 1),
            _person(2, 45, 5, 30_000, marital=1, spouse=3),
            _person(3, 44, 10, 30_000, marital=1, spouse=2),
        ],
        [1, 2, 2],
        {1: SINGLE, 2: "JOINT"},
    ),
    # Line 3 supplies $60,000 / 4 > $80,000 / 8 for parent 4 in case 4.
    # The parent's $30,000 exceeds the income limit in case 4b.
    "4": (_competing_parents(20_000, 60_000, 0), [2, 2, 3, 3], {2: HOH, 3: HOH}),
    "4b": (
        _competing_parents(60_000, 10_000, 30_000),
        [2, 2, 3, 4],
        {2: HOH, 3: SINGLE, 4: SINGLE},
    ),
    # Line 6 is a stepsibling's grandchild. This known path overrides
    # code 10 and supplies no shared ancestor for an (H) claim.
    "5": (
        [
            _person(1, 65, 1, 120_000, [2]),
            _person(2, 88, 8, 20_000, marital=1, spouse=3),
            _person(3, 86, 10, 20_000, marital=1, spouse=2),
            _person(4, 60, 10, 20_000, [3]),
            _person(5, 41, 10, 20_000, [4]),
            _person(6, 24, 10, parents=[5]),
        ],
        [1, 2, 2, 4, 5, 6],
        {1: SINGLE, 2: "JOINT", 4: SINGLE, 5: SINGLE, 6: SINGLE},
    ),
    # Line 3 files jointly. Of their $22,500 share, line 1 pays $15,000
    # and line 2 pays $7,500. Only line 1 supplies a majority.
    "6": (
        [
            _person(1, 60, 1, 60_000, marital=4),
            _person(2, 55, 12, 30_000, marital=4),
            _person(3, 18, 5, parents=[1, 2], marital=1, spouse=4),
            _person(4, 20, 10, marital=1, spouse=3),
        ],
        [1, 2, 4, 4],
        {1: SURVIVING, 2: SINGLE, 4: "JOINT"},
    ),
    # Both parents have AGI of 10 + 20 = 30 cents. Lower line wins.
    "7": (
        [
            _person(1, 40, 1, 0.10, SEMP_VAL=0.20, PTOTVAL=0.30),
            _person(2, 40, 12, 0.10, SS_VAL=0.20, PTOTVAL=0.30),
            _person(3, 7, 5, parents=[1, 2]),
        ],
        [1, 2, 1],
        {1: HOH, 2: SINGLE},
    ),
    # The relative receives $8,250 - $4,500 = $3,750 < $4,125.
    # A never-married teen gets neither under-15 presumption. An adult
    # does, and code 10 counts toward head of household.
    "8a": (
        [_person(1, 17, 1, 12_000), _person(2, 14, 10, 4_500)],
        [1, 2],
        {1: SINGLE, 2: SINGLE},
    ),
    "8b": (
        [_person(1, 17, 2), _person(2, 12, 14)],
        [1, 2],
        {1: SINGLE, 2: SINGLE},
    ),
    "8c": (
        [_person(1, 40, 1, 12_000), _person(2, 14, 10, 4_500)],
        [1, 1],
        {1: HOH},
    ),
    # The missing value falls back to $30,000, above $90,000 / 4.
    "P2a": (
        [_person(1, 50, 1, 60_000), _person(2, 78, 8, SS_VAL=30_000, PTOTVAL=None)],
        [1, 2],
        {1: SINGLE, 2: SINGLE},
    ),
    # The cycles 2 -> 3 -> 2 and 2 -> 3 -> 1 -> 2 lose all four edges.
    "P2b": (
        [
            _person(1, 45, 1, 60_000, [3]),
            _person(2, 25, 5, parents=[3]),
            _person(3, 70, 8, 40_000, [2]),
        ],
        [1, 2, 3],
        {1: SINGLE, 2: SINGLE, 3: SINGLE},
    ),
    # Two reference people leave code 5 without a parent.
    "P2c": (
        [_person(1, 50, 1, 50_000), _person(2, 45, 2, 40_000), _person(3, 17, 5)],
        [1, 2, 3],
        {1: SINGLE, 2: SINGLE, 3: SINGLE},
    ),
    # Line 2 files jointly. The spouse split covers the full $60,000
    # share, leaving no support for line 1 to supply.
    "P2d": (
        [
            _person(1, 60, 1, 60_000, marital=4),
            _person(2, 18, 5, parents=[1], marital=1, spouse=3),
            _person(3, 20, 10, 120_000, marital=1, spouse=2),
        ],
        [1, 3, 3],
        {1: SINGLE, 3: "JOINT"},
    ),
}


def actual(rows, census=False):
    frame = pd.DataFrame(rows)
    mode = "census_documented" if census else "policyengine"
    assignments, units = construct_tax_units(frame, year=2024, mode=mode)
    heads = {
        unit: line
        for line, unit, role in zip(
            frame.A_LINENO,
            assignments.TAX_ID,
            assignments.tax_unit_role_input,
            strict=True,
        )
        if role == b"HEAD"
    }
    statuses = {
        heads[u.TAX_ID]: u.filing_status_input.decode() for u in units.itertuples()
    }
    return [heads[u] for u in assignments.TAX_ID], statuses


@pytest.mark.parametrize("name", CASES)
def test_kinship_claims_and_filing_status(name):
    rows, heads, statuses = CASES[name]
    assert actual(rows, census=name == "L") == (heads, statuses)
    if len(rows) > 1:
        assert actual(rows[::-1]) == (heads[::-1], statuses)


@pytest.mark.parametrize("name", ["M1", "M2"])
def test_cycle_resolution_is_independent_of_starting_row(name):
    rows, heads, statuses = CASES[name]
    for order in permutations(range(len(rows))):
        expected = [heads[i] for i in order]
        assert actual([rows[i] for i in order]) == (expected, statuses)


def _assert_units(frame, ids, roles, statuses, *, mode="policyengine", related=None):
    assignments, units = construct_tax_units(frame, year=2024, mode=mode)
    assert assignments.TAX_ID.tolist() == ids
    assert assignments.tax_unit_role_input.str.decode("ascii").tolist() == roles
    if related is not None:
        assert assignments.is_related_to_head_or_spouse.tolist() == related
    assert units.TAX_ID.tolist() == list(range(1, len(statuses) + 1))
    assert units.filing_status_input.str.decode("ascii").tolist() == statuses


def test_siblings_grandchild_qualifies_head_by_child_claim():
    _assert_units(
        pd.DataFrame(CASES["A"][0]),
        [1, 2, 2, 1],
        ["HEAD", "HEAD", "DEPENDENT", "DEPENDENT"],
        [HOH, HOH],
    )


def test_joint_child_without_majority_support_cannot_qualify_widowed_parent():
    # The joint return bars the child claim. Line 3 supplies only
    # ($60,000 - $30,000) * 120 / 150 = $24,000 of line 1's $60,000 share.
    frame = pd.DataFrame(
        [
            _person(1, 18, 1, 30_000, marital=1, spouse=2),
            _person(2, 25, 4, 30_000, marital=1, spouse=1),
            _person(3, 55, 8, 120_000, marital=4),
        ]
    )
    _assert_units(frame, [1, 1, 2], ["HEAD", "SPOUSE", "HEAD"], ["JOINT", SINGLE])


def test_widowed_parents_compete_for_nonjoint_reference_child():
    # Neither parent can claim the reference person as a dependent. For
    # survivor status, line 3 wins by AGI even though line 2 pays a majority.
    rows = [
        _person(1, 18, 1),
        _person(2, 55, 8, 30_000, marital=4, PTOTVAL=60_000),
        _person(3, 54, 8, 60_000, marital=4, PTOTVAL=30_000),
    ]
    assert actual(rows) == ([1, 2, 3], {1: SINGLE, 2: SINGLE, 3: SURVIVING})


@pytest.mark.parametrize(
    ("wages", "benefit", "ids", "statuses"),
    [
        pytest.param(10_000.09, "10000.095", [1, 2, 2], [SINGLE, HOH], id="up"),
        pytest.param(10_000.08, "10000.085", [1, 2, 1], [HOH, SINGLE], id="down"),
    ],
)
def test_social_security_half_cents_round_to_even(wages, benefit, ids, statuses):
    # $10,000.095 rounds to $10,000.10. At $10,000.085 the rounded AGIs
    # tie at $10,000.08, so line 1 wins.
    frame = pd.DataFrame(
        [
            _person(1, 40, 1, wages),
            _person(2, 41, 12),
            _person(3, 7, 5, parents=[1, 2]),
        ]
    ).drop(columns="PTOTVAL")
    frame["SS_VAL"] = ["0", benefit, "0"]
    _assert_units(frame, ids, ["HEAD", "HEAD", "DEPENDENT"], statuses)
    # Census ranks the unrounded dollars, so line 2 wins in both cases.
    assert actual(frame, census=True) == ([1, 2, 2], {1: SINGLE, 2: HOH})


def test_reported_total_and_ssi_round_half_cents_to_even():
    # $10,000.16 less $600.06 leaves exactly half of the child's support.
    frame = pd.DataFrame(
        [
            _person(1, 45, 1, 27_600.24, SSI_VAL=0, PTOTVAL=27_600.24),
            _person(2, 16, 5, 9_400.10, SSI_VAL=600.065, PTOTVAL=10_000.165),
        ]
    )
    _assert_units(frame, [1, 1], ["HEAD", "DEPENDENT"], [HOH])
    # Census leaves a 16-year-old without parent pointers in a separate unit.
    _assert_units(
        frame,
        [1, 2],
        ["HEAD", "HEAD"],
        [SINGLE, SINGLE],
        mode="census_documented",
        related=[True, True],
    )


@pytest.mark.parametrize(
    ("line", "dtype"),
    [(3, np.int64), (2**63, np.uint64), (str(2**63), object)],
    ids=["small", "uint64", "string"],
)
def test_parent_pointer_matches_exact_line_number(line, dtype):
    frame = pd.DataFrame(
        [
            _person(1, 45, 2, 40_000, PEPAR1=0),
            _person(2, 16, 12, parents=[line]),
            _person(line, 40, 12, 60_000, PEPAR1=0),
        ]
    ).drop(columns="PTOTVAL")
    frame = frame.astype({"A_LINENO": dtype, "PEPAR1": dtype})
    for mode in ("policyengine", "census_documented"):
        _assert_units(
            frame,
            [1, 2, 2],
            ["HEAD", "DEPENDENT", "HEAD"],
            [SINGLE, HOH],
            mode=mode,
            related=[True, True, True],
        )


@pytest.mark.parametrize("column", ["PH_SEQ", "A_LINENO", "PEPAR1", "A_SPOUSE"])
def test_fractional_identifier_is_refused(column):
    # Whole floats still match. Cutting 1.5 to 1 would point at the wrong line.
    frame = pd.DataFrame([_person(1, 40, 1, 60_000), _person(2, 7, 5, 0, [1])])
    frame = frame.astype({column: float})
    _assert_units(frame, [1, 1], ["HEAD", "DEPENDENT"], [HOH])
    frame.loc[1, column] = 1.5
    with pytest.raises(ValueError, match=f"{column} requires a whole number"):
        construct_tax_units(frame, year=2024)


def test_zero_wages_with_underflow_raising():
    frame = pd.DataFrame([_person(1, 40, 1, 60_000), _person(2, 7, 5, 0, [1])])
    with np.errstate(under="raise"):
        for mode in ("policyengine", "census_documented"):
            _assert_units(
                frame,
                [1, 1],
                ["HEAD", "DEPENDENT"],
                [HOH],
                mode=mode,
                related=[True, True],
            )


def test_half_cents_ignore_caller_decimal_context():
    # Line 2's $10,000.015 rounds to one cent more than line 1's wages.
    frame = pd.DataFrame(
        [
            _person(1, 40, 1, 10_000.01),
            _person(2, 41, 12),
            _person(3, 7, 5, parents=[1, 2]),
        ]
    ).drop(columns="PTOTVAL")
    frame["SS_VAL"] = ["0", "10000.015", "0"]
    with decimal.localcontext() as context:
        context.prec = 6
        context.clear_flags()
        before = repr(context)
        for mode in ("policyengine", "census_documented"):
            _assert_units(
                frame,
                [1, 2, 2],
                ["HEAD", "HEAD", "DEPENDENT"],
                [SINGLE, HOH],
                mode=mode,
                related=[True, True, True],
            )
            assert decimal.getcontext() is context
            assert repr(context) == before


@pytest.mark.parametrize("spouses", [(2, 1), (0, 0)], ids=["pointers", "code"])
def test_separated_stepparent_with_resident_spouse_keeps_child(spouses):
    # Line 1 wins among three parents by AGI. The resident spouse link
    # rules out HOH even when only code 4 establishes that link.
    frame = pd.DataFrame(
        [
            _person(1, 45, 1, 60_000, marital=6, spouse=spouses[0]),
            _person(2, 43, 4, 30_000, marital=6, spouse=spouses[1]),
            _person(3, 17, 12, parents=[2, 4]),
            _person(4, 45, 12, 40_000),
        ]
    )
    _assert_units(
        frame,
        [1, 2, 1, 3],
        ["HEAD", "HEAD", "DEPENDENT", "HEAD"],
        ["SEPARATE", "SEPARATE", SINGLE],
    )


def test_string_line_renumbering_preserves_unit_ids_and_status_order():
    for line in ("9", "10"):
        frame = pd.DataFrame(
            [
                _person("2", 40, 2, 60_000),
                _person(line, 45, 14, 30_000, marital=6),
            ]
        )
        _assert_units(frame, [1, 2], ["HEAD", "HEAD"], [SINGLE, "SEPARATE"])
        _assert_units(frame.iloc[::-1], [2, 1], ["HEAD", "HEAD"], [SINGLE, "SEPARATE"])


def test_string_household_ids_sort_numerically():
    frame = pd.DataFrame(
        [
            _person(1, 45, 2, 30_000, marital=6, PH_SEQ="10"),
            _person(1, 40, 2, 60_000, PH_SEQ="2"),
        ]
    )
    _assert_units(frame, [2, 1], ["HEAD", "HEAD"], [SINGLE, "SEPARATE"])


def test_surviving_spouse_can_count_joint_child_with_majority_support():
    # The child files jointly. Line 1 covers the child's full $20,000 share.
    rows = [
        _person(1, 60, 1, 60_000, marital=4),
        _person(2, 18, 5, marital=1, spouse=3),
        _person(3, 20, 10, marital=1, spouse=2),
    ]
    assert actual(rows) == ([1, 3, 3], {1: SURVIVING, 3: "JOINT"})


@pytest.mark.parametrize(
    ("wages", "status"), [(19_999.99, SURVIVING), (20_000, SINGLE)]
)
def test_surviving_spouse_still_requires_majority_support_for_adult_child(
    wages, status
):
    # At $20,000 the child supplies exactly half the $40,000 share.
    # One cent less gives the widowed parent a strict majority.
    rows = [
        _person(1, 60, 1, 60_000, marital=4),
        _person(2, 26, 5, wages, [1]),
    ]
    assert actual(rows) == ([1, 2], {1: status, 2: SINGLE})


@pytest.mark.parametrize(("wages", "expected"), [(5_049.99, 1), (5_050, 2)])
def test_loss_does_not_reduce_gross_income_or_create_negative_support(wages, expected):
    # The loss exceeds the whole family's wages. It contributes $0 to the
    # support pool, leaving $60,000 / 2 per person. Only 504,999 < 505,000.
    rows = [
        _person(1, 50, 1, 60_000),
        _person(2, 78, 8, wages, SEMP_VAL=-70_000, PTOTVAL=wages - 70_000),
    ]
    assert actual(rows)[0] == [1, expected]


@pytest.mark.parametrize(("wages", "expected"), [(0.02, 3), (0.03, 1)])
def test_odd_cent_spouse_income_split(wages, expected):
    # Each spouse supplies half a cent. At 2 cents the claimant provides
    # (1 - 1/2) * 2 / (3 - 1/2) = 2/5 cent < 1/2. At 3 cents they provide
    # (4/3 - 1/2) * 3 / (4 - 1/2) = 5/7 cent > 2/3.
    rows = [
        _person(1, 40, 1, wages, [2]),
        _person(2, 65, 8, 0.01, marital=1, spouse=3),
        _person(3, 67, 8, marital=1, spouse=2),
    ]
    assert actual(rows)[0] == [1, expected, expected]


def test_parent_claims_rechecked_after_couple_becomes_dependent():
    # Line 2 initially claims line 1, so line 4 loses its filing parent.
    # Line 4 supplies $30,000 > $30,000 / 8 itself and then covers all
    # $7,500 per relative, including 1 after the couple is claimed.
    rows = [
        _person(1, 34, 1, parents=[2], disabled=True),
        _person(2, 60, 12, marital=1, spouse=3, disabled=True),
        _person(3, 21, 7, marital=1, spouse=2),
        _person(4, 15, 11, 30_000, [1]),
    ]
    assert actual(rows) == ([4] * 4, {4: HOH})


def test_parent_tie_uses_head_line_before_age():
    # The parents have equal $30,000 proxies. Line 1 is younger and wins.
    rows = [
        _person(1, 35, 1, 30_000),
        _person(2, 45, 12, 30_000),
        _person(3, 7, 5, parents=[2, 1]),
    ]
    assert actual(rows) == ([1, 2, 1], {1: HOH, 2: SINGLE})


@pytest.mark.parametrize("code", [5, 8, 9])
def test_reversed_code_alone_does_not_claim_reference_person(code):
    # R stays independent even where $60,000 would cover all $30,000.
    rows = [_person(1, 40, 1), _person(2, 65 if code == 8 else 25, code, 60_000)]
    assert actual(rows) == ([1, 2], {1: SINGLE, 2: SINGLE})


@pytest.mark.parametrize(
    ("parent_wages", "expected", "statuses"),
    [
        # Line 1 can claim disabled child 2, who can claim 17-year-old 3. Each
        # direct pointer bypasses self-support. Line 3 provides $38,742 of
        # their own $18,914 share, so 1 cannot claim them. Line 3 pays
        # 38,742 / 56,742 > 1/2 of line 1's share, so can claim 1 but not 2,
        # whose $18,000 exceeds $5,050. If 1 claims 2, then 3 files and
        # claims 1, 2 files and claims 3, and 1 files again. The relative
        # claim on 1 ranks below both parents' claims, so it goes.
        pytest.param(18_000, {1: 1, 2: 1, 3: 3}, {1: HOH, 3: SINGLE}, id="unstable"),
        # With no wages, 2 is also line 3's dependent. That answer is stable.
        pytest.param(0, {1: 3, 2: 3, 3: 3}, {3: HOH}, id="stable"),
    ],
)
def test_unstable_claims_give_up_the_weakest_one(parent_wages, expected, statuses):
    rows = [
        _person(1, 77, 1),
        _person(2, 45, 5, parent_wages, [1], disabled=True),
        _person(3, 17, 7, 38_742, [2]),
    ]
    for order in permutations(rows):
        heads, found = actual(list(order))
        lines = [row["A_LINENO"] for row in order]
        assert dict(zip(lines, heads, strict=True)) == expected
        assert found == statuses


def test_household_member_rule_excludes_own_spouse():
    # Mutual spouse pointers with marital code 3 leave two separate units.
    # Line 1's parent gives line 1 an ancestor, so the (H) path through a
    # spouse would otherwise lead straight back to line 2.
    rows = [
        _person(1, 45, 1, 60_000, [3], marital=3, spouse=2),
        _person(2, 44, 3, marital=3, spouse=1),
        _person(3, 70, 8),
    ]
    heads, _ = actual(rows)
    assert heads == [1, 2, 1]


@pytest.mark.parametrize(
    "relative",
    [
        _person(2, 42, 9, 60_000),
        _person(2, 66, 8, 60_000),
        _person(2, 35, 5, 60_000, [1]),
    ],
    ids=["sibling", "parent", "own-child"],
)
def test_foster_child_stays_with_foster_parent(relative):
    # The placement makes line 3 nobody's niece, nephew or grandchild, so
    # the relative's $60,000 never competes with line 1's $30,000.
    rows = [_person(1, 50, 1, 30_000), relative, _person(3, 8, 11)]
    assert actual(rows) == ([1, 2, 1], {1: HOH, 2: SINGLE})
    # A child of the foster child is still line 1's qualifying child.
    rows[2] = _person(3, 17, 11)
    rows.append(_person(4, 0, 12, 0, [3]))
    assert actual(rows) == ([1, 2, 1, 1], {1: HOH, 2: SINGLE})


def test_reference_spouse_code_and_contradictory_pointer():
    # With no pointers, the married couple shares $80,000. A mutual
    # pointer to line 3 overrides the spouse code on line 2.
    rows = [
        _person(1, 45, 1, 40_000, marital=1),
        _person(2, 45, 4, 40_000, marital=1),
    ]
    assert actual(rows) == ([1, 1], {1: "JOINT"})
    rows[0]["A_SPOUSE"] = 3
    rows.append(_person(3, 44, 12, 40_000, marital=1, spouse=1))
    assert actual(rows) == ([1, 2, 1], {1: "JOINT", 2: SINGLE})


def test_foster_placement_does_not_create_siblings():
    # Line 2 covers both other people's shares of $60,000 / 3. Line 1's
    # foster placement cannot make line 3 a sibling of line 2.
    rows = [
        _person(1, 60, 1),
        _person(2, 30, 5, 60_000, [1]),
        _person(3, 15, 11),
    ]
    assert actual(rows) == ([2, 2, 3], {2: HOH, 3: SINGLE})


def test_adult_grandniece_only_qualifies_under_household_rule():
    # The sibling and niece exceed $5,050. The grandniece is over 18,
    # so line 1's $90,000 / 4 > $120,000 / 8 supports only an (H) claim.
    rows = [
        _person(1, 61, 1, 90_000),
        _person(2, 60, 9, 15_000),
        _person(3, 43, 10, 15_000, [2]),
        _person(4, 24, 10, 0, [3]),
    ]
    assert actual(rows) == ([1, 2, 3, 1], {1: SINGLE, 2: SINGLE, 3: SINGLE})


_INVARIANCE_SETTINGS = settings(
    max_examples=200,
    deadline=None,
    database=None,
    derandomize=os.environ.get("MICROUNIT_HYPOTHESIS_SWEEP") != "1",
)


@st.composite
def _person_frames(draw):
    # Allow missing lines, contradictory pointers, cycles and ambiguous
    # references. Some draws mix two households in the same frame.
    n = draw(st.integers(2, 8))
    pointer = st.integers(-1, n + 1)
    rows = [
        _person(
            i,
            draw(st.sampled_from([1, 14, 17, 18, 23, 40, 70])),
            draw(st.sampled_from(list(CPSRelationshipCode))),
            draw(st.sampled_from([0, 4_500, 5_050, 60_000])),
            [draw(pointer), draw(pointer)],
            marital=draw(st.integers(1, 7)),
            spouse=draw(pointer),
            disabled=draw(st.booleans()),
            PH_SEQ=draw(st.sampled_from([1, 1, 1, 2])),
        )
        for i in range(1, n + 1)
    ]
    return pd.DataFrame(rows)


@_INVARIANCE_SETTINGS
@given(_person_frames(), st.data())
def test_shuffling_rows_preserves_assignments_and_units(frame, data):
    order = data.draw(st.permutations(range(len(frame))))
    assignments, units = construct_tax_units(frame, year=2024)
    shuffled, shuffled_units = construct_tax_units(frame.iloc[order], year=2024)
    pd.testing.assert_frame_equal(shuffled, assignments.iloc[order])
    pd.testing.assert_frame_equal(shuffled_units, units)


@_INVARIANCE_SETTINGS
@given(_person_frames(), st.data())
def test_order_preserving_line_numbers_preserve_assignments_and_units(frame, data):
    # Include the missing line n + 1 so a dangling pointer stays dangling.
    n = len(frame) + 1
    gaps = data.draw(st.lists(st.integers(1, 20), min_size=n, max_size=n))
    labels = dict(enumerate(accumulate(gaps), start=1))
    renamed = frame.copy()
    for column in ("A_LINENO", "PEPAR1", "PEPAR2", "A_SPOUSE"):
        renamed[column] = [labels.get(line, line) for line in frame[column]]
    assignments, units = construct_tax_units(frame, year=2024)
    relabeled, relabeled_units = construct_tax_units(renamed, year=2024)
    pd.testing.assert_frame_equal(relabeled, assignments)
    pd.testing.assert_frame_equal(relabeled_units, units)
