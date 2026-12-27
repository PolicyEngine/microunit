"""Boundary conditions for building and ranking PolicyEngine claims."""

import pandas as pd
import pytest
from test_kinship_cases import CASES, HOH, SINGLE, SURVIVING, _person, actual

from microunit import (
    CPSRelationshipCode,
    construct_tax_units,
    qualifying_child_age_test,
    rule_helpers,
)
from microunit import tax_unit_construction as tax


@pytest.mark.parametrize(
    "year,income,monthly",
    [
        (2013, 3900, 1040),
        (2018, 4150, 1180),
        (2024, 5050, 1550),
        (2025, 5200, 1620),
        (2026, 5300, 1690),
        (2027, 5500, 1770),
        (2030, 5500, 1770),
    ],
)
def test_packaged_limits(year, income, monthly):
    assert rule_helpers.dependent_gross_income_limit(year) == income
    assert rule_helpers.substantial_gainful_activity_amount(year) == monthly
    for student, cutoff in [(False, 19), (True, 24)]:
        assert qualifying_child_age_test(cutoff - 1, student, year=year)
        assert not qualifying_child_age_test(cutoff, student, year=year)


@pytest.mark.parametrize("age", [18, 19, 23, 24])
@pytest.mark.parametrize("student", [False, True])
def test_age_boundaries(age, student):
    expected = age < (24 if student else 19)
    assert qualifying_child_age_test(age, student, year=2024) == expected
    assert qualifying_child_age_test(age, student) == expected


def test_age_overrides():
    assert qualifying_child_age_test(19, False, False, 20, 25)
    assert qualifying_child_age_test(24, True, student_age_limit=25, year=2024)
    assert not qualifying_child_age_test(24, True, year=1988)
    assert qualifying_child_age_test(45, True, True, year=2024)


@pytest.mark.parametrize("mode", ["policyengine", "census_documented"])
def test_age_cutoff_changes_by_tax_year(monkeypatch, mode):
    limits = {"non_student": {2013: 17, 2025: 18}, "student": {1989: 24}}
    monkeypatch.setattr(rule_helpers, "_age_limits", lambda: limits)
    assert qualifying_child_age_test(17)
    rows = [_person(1, 45, 1, 50000), _person(2, 17, 5, 9000, parents=[1])]
    for year, expected in [(2024, [1, 2]), (2025, [1, 1])]:
        assignments, _ = construct_tax_units(pd.DataFrame(rows), year, mode=mode)
        assert assignments.TAX_ID.tolist() == expected


def _rules(rows):
    people = tax._prepare_household_people(pd.DataFrame(rows), 1)
    graph = tax.KinshipGraph(people)
    units, _, _ = tax._build_base_tax_units(people, graph)
    return tax._DependencyRules(graph, units, 2024)


def test_relationship_code_vocabulary():
    assert {code.name: code.value for code in CPSRelationshipCode} == {
        "REFERENCE_PERSON_WITH_RELATIVES": 1,
        "REFERENCE_PERSON_WITHOUT_RELATIVES": 2,
        "HUSBAND": 3,
        "WIFE": 4,
        "OWN_CHILD": 5,
        "GRANDCHILD": 7,
        "PARENT": 8,
        "SIBLING": 9,
        "OTHER_RELATIVE": 10,
        "FOSTER_CHILD": 11,
        "NONRELATIVE_WITH_RELATIVES": 12,
        "PARTNER_OR_ROOMMATE": 13,
        "NONRELATIVE_WITHOUT_RELATIVES": 14,
    }


@pytest.mark.parametrize("column", ["A_SPOUSE", "PEPAR1", "PEPAR2"])
@pytest.mark.parametrize("value", [0, -1, None, "", " ", 99])
def test_unrelated_minor_needs_no_positive_pointers(column, value):
    rows = [_person(1, 30, 2), _person(2, 14, 14, 9_000, **{column: value})]
    assignments, units = construct_tax_units(pd.DataFrame(rows), 2024)
    assert assignments.TAX_ID.tolist() == [1, 2 if value == 99 else 1]
    assert assignments.is_related_to_head_or_spouse.tolist() == [True, value == 99]
    assert set(units.filing_status_input) == {b"SINGLE"}


@pytest.mark.parametrize("marital", range(1, 7))
def test_ever_married_teen_can_use_both_presumptions(marital):
    # No money for a relative claim. An absent parent isn't a resident parent.
    rows = [
        _person(1, 17, 1, marital=marital),
        _person(2, 14, 10, parents=[99]),
        _person(3, 14, 14),
    ]
    assert actual(rows) == ([1, 1, 1], {1: "SEPARATE" if marital == 6 else HOH})


@pytest.mark.parametrize("code", [5, 7, 9, 11])
def test_under_15_presumption_cannot_bypass_failed_child_support(code):
    rows = [_person(1, 50, 1), _person(2, 14, code, 4_000)]
    assert actual(rows) == ([1, 2], {1: SINGLE, 2: SINGLE})


@pytest.mark.parametrize("refs", [(12, 12), (1, 2)])
def test_no_unique_reference_disables_all_code_edges_and_presumptions(refs):
    rows = [
        _person(1, 30, refs[0], 70_000, marital=1),
        _person(2, 45, refs[1], 10_000),
        _person(3, 40, 4, marital=1),
        _person(4, 10, 5),
        _person(5, 12, 10),
        _person(6, 12, 14),
        _person(7, 50, 8),
        _person(8, 12, 7),
        _person(9, 12, 9),
        _person(10, 12, 11),
    ]
    assert actual(rows) == (list(range(1, 11)), dict.fromkeys(range(1, 11), SINGLE))
    assert _rules(rows).graph.reference is None


@pytest.mark.parametrize(
    ("ref_spouse", "first_spouse", "first_parent", "second_spouse", "match"),
    [
        (0, 0, 0, 0, None),  # two plausible codes
        (2, 0, 0, 0, 2),  # the reference pointer disambiguates
        (0, 1, 0, 99, 2),  # only the first passes
        (0, 0, 1, 0, 3),  # a parent pointer vetoes inference
        (99, 1, 0, 0, None),  # the reference names an absent spouse
        (2, 1, 1, 0, 2),  # mutual pointers independently suffice
    ],
)
def test_spouse_inference_is_unique_among_eligible_codes(
    ref_spouse, first_spouse, first_parent, second_spouse, match
):
    rows = [
        _person(1, 40, 2, marital=2, spouse=ref_spouse),
        _person(2, 50, 3, parents=[first_parent], marital=1, spouse=first_spouse),
        _person(3, 60, 4, marital=2, spouse=second_spouse),
    ]
    assert _rules(rows).graph.spouses == ({} if match is None else {1: match, match: 1})


@pytest.mark.parametrize(
    ("ages", "codes", "head"),
    [
        ((20, 50), (1, 4), 1),
        ((20, 50), (1, 2), 2),
        ((20, 50), (12, 12), 2),
        ((20, 20), (12, 12), 1),
    ],
)
def test_joint_head_precedence(ages, codes, head):
    rows = [
        _person(1, ages[0], codes[0], marital=2, spouse=2),
        _person(2, ages[1], codes[1], marital=1, spouse=1),
    ]
    assert actual(rows[::-1]) == ([head, head], {head: "JOINT"})


def test_nonjoint_spouse_has_parent_priority_but_no_pointer_exception():
    rows = [
        _person(1, 40, 12, 20_000, marital=3, spouse=2),
        _person(2, 42, 12, 30_000, marital=1, spouse=1),
        _person(3, 20, 12, 90_000, [1]),
        _person(4, 10, 12, parents=[1]),
    ]
    assert actual(rows) == ([1, 2, 3, 2], {1: SINGLE, 2: HOH, 3: SINGLE})
    rows[3]["PTOTVAL"] = 40_000
    assert actual(rows) == ([1, 2, 3, 1], {1: HOH, 2: SINGLE, 3: SINGLE})


@pytest.mark.parametrize(
    "flag", ["PEDISDRS", "PEDISEAR", "PEDISEYE", "PEDISOUT", "PEDISPHY", "PEDISREM"]
)
@pytest.mark.parametrize("value", [1, 2])
def test_disability_requires_one_and_waives_both_age_tests(flag, value):
    rows = [_person(1, 30, 1, 60_000), _person(2, 35, 9, 6_000, **{flag: value})]
    assert actual(rows)[0] == [1, 1 if value == 1 else 2]


@pytest.mark.parametrize(
    ("age", "enrollment", "full_time", "school", "head"),
    [
        (18, 0, 0, 0, 1),
        (19, 0, 1, 1, 2),
        (23, 1, 1, 0, 1),
        (23, 1, 2, 1, 1),
        (23, 1, 0, 2, 1),
        (23, 1, 0, 3, 2),
        (24, 1, 1, 2, 2),
    ],
)
def test_student_evidence_and_strict_ages(age, enrollment, full_time, school, head):
    rows = [
        _person(1, 50, 1, 60_000),
        _person(2, age, 5, 6_000, A_ENRLW=enrollment, A_FTPT=full_time, A_HSCOL=school),
    ]
    assert actual(rows)[0] == [1, head]


def test_one_joint_claim_uses_both_incomes_and_the_older_filers_age():
    rows = [
        _person(1, 17, 1, 15_000, marital=1, spouse=2),
        _person(2, 35, 4, 15_000, marital=1, spouse=1),
        _person(3, 40, 12, 29_999),
        _person(4, 18, 5, parents=[1, 3]),
    ]
    assert actual(rows) == ([1, 1, 3, 1], {1: "JOINT", 3: SINGLE})


def test_joint_protection_and_individual_support_without_a_pointer():
    # Child age protects the couple's joint return. The child contributes
    # $21,000 individually. After the spouse split, the parent supplies
    # ($40,000 - $10,500) * 99 / 109.5 > $20,000 for the support test.
    rows = [
        _person(1, 60, 1, 99_000, marital=4),
        _person(2, 18, 5, marital=1, spouse=3, PTOTVAL=21_000),
        _person(3, 22, 10, marital=1, spouse=2),
    ]
    assert not _rules(rows)._passes_self_support(2)
    assert actual(rows) == ([1, 3, 3], {1: SURVIVING, 3: "JOINT"})
    # The child now contributes $0 individually, but files jointly. The
    # spouse split covers $60,000 of $73,000, ruling out majority support.
    rows[1]["PTOTVAL"] = 0
    rows[2].update(WSAL_VAL=120_000, PTOTVAL=120_000)
    assert _rules(rows)._passes_self_support(2)
    assert actual(rows) == ([1, 3, 3], {1: SINGLE, 3: "JOINT"})


def test_grandchild_insertion_preserves_pointers_and_skips_redundant_edges():
    rows = [
        _person(1, 40, 1, parents=[2]),
        _person(2, 65, 7),  # inserting a path to 2 would create a cycle
        _person(3, 22, 5),
        _person(4, 2, 7, parents=[3]),
        _person(5, 1, 7),
    ]
    graph = _rules(rows).graph
    assert graph.dropped_cycles == set()
    assert graph.pointers == {(2, 1), (3, 4)}
    assert graph.parents[2] == set()
    assert graph.parents[4] == {3}
    assert graph.parents[5] == {-5}
    assert graph.parents[-5] == {1}
    assert graph.family(1) == {1, 2, 3, 4, 5}


def test_diagnostics_record_all_cycles_and_only_necessary_removals():
    assert _rules(CASES["P2b"][0]).graph.dropped_cycles == {
        (1, 2),
        (2, 3),
        (3, 1),
        (3, 2),
    }
    for name in ("1", "2"):
        rules = _rules(CASES[name][0])
        rules.settle()
        assert rules.dropped_claims == []
    rules = _rules(
        [
            _person(1, 77, 1),
            _person(2, 45, 5, 18_000, [1], disabled=True),
            _person(3, 17, 7, 38_742, [2]),
        ]
    )
    for _ in range(2):
        rules.settle()
        assert rules.dropped_claims == [
            tax._Claim(("single", 1), ("single", 3), "graph_qr", 1)
        ]


def test_claim_rank_breaks_the_last_tie_by_target_head_line():
    rules = _rules([_person(1, 40, 1), _person(2, 10, 5), _person(3, 10, 5)])
    winners = rules.settle()
    assert rules._rank(winners[("single", 2)]) > rules._rank(winners[("single", 3)])


def test_known_code_10_path_allows_a_spouse_at_both_ends_and_the_top():
    # 1 -- 2 <- 3 -- 4 -> 5 -- 6. The spouses file separately.
    # Without the top marriage, 6 has only the presumed relationship.
    rows = [
        _person(1, 45, 1, 100_000, marital=3, spouse=2),
        _person(2, 45, 4, 7_000, [3], marital=3, spouse=1),
        _person(3, 65, 12, 7_000, marital=3, spouse=4),
        _person(4, 65, 12, 7_000, marital=3, spouse=3),
        _person(5, 40, 12, 7_000, [4], marital=3, spouse=6),
        _person(6, 40, 10, marital=3, spouse=5),
    ]
    assert actual(rows)[0] == [1, 2, 3, 4, 5, 6]
    rows[2]["A_SPOUSE"] = 0
    assert actual(rows) == (
        [1, 2, 3, 4, 5, 1],
        {1: HOH, 2: SINGLE, 3: SINGLE, 4: SINGLE, 5: SINGLE},
    )


def test_blank_total_uses_rounded_components_and_positive_transfers_per_row():
    rows = [
        _person(1, 50, 1, 60_000, PTOTVAL=30_000),
        _person(2, 75, 8, 1.234, SS_VAL=2.344, SSI_VAL=0.104, PAW_VAL=-1, PTOTVAL=None),
        _person(3, 80, 8, 2, SS_VAL=-4, SSI_VAL=1, PAW_VAL=3, PTOTVAL=""),
    ]
    rules = _rules(rows)
    assert rules.income == {1: 6_000_000, 2: 734, 3: 1200}
    assert rules.rows[2].own_support_income == 714
    assert rules.rows[3].own_support_income == 400
    assert rules.rows[2].claimant_income == 357


def test_gross_income_rounds_each_decimal_component_before_adding():
    # The last wage is just above a half cent, so it rounds up despite
    # the even cent below it. The first two rows have exact decimal ties.
    frame = pd.DataFrame(
        {
            "WSAL_VAL": [1.015, 1.005, 1.0050000000000001],
            "SEMP_VAL": [1.015, 1.005, 0],
        }
    )
    assert tax.estimate_dependent_gross_income(frame).tolist() == [2.04, 2.00, 1.01]


def test_separated_stepparent_claims_child_and_files_separately():
    rows = [
        _person(1, 45, 1, 60_000, spouse=2, marital=6),
        _person(2, 43, 4, 30_000, spouse=1, marital=6),
        _person(3, 17, 12, parents=[2]),
    ]
    assert actual(rows) == ([1, 2, 1], {1: "SEPARATE", 2: "SEPARATE"})
