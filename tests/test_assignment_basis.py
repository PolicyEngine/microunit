"""Check the private record of which rule assigned each person."""

import pandas as pd
import pytest
from test_kinship_cases import CASES

from microunit import tax_unit_construction as current


def _heads(people, assignment):
    keys, roles, _, _ = assignment
    heads = {keys[p.index]: p.line_no for p in people if roles[p.index] == "HEAD"}
    return [heads[keys[p.index]] for p in people]


def test_each_claim_records_its_basis():
    # $121,000 / 10 = $12,100 each. Line 1 supplies $8,000 > $6,050 for
    # each zero earner. Line 7 has $0 gross and gets only
    # ($12,100 - $11,000) * 80 / 110 = $800 from line 1, so needs the
    # under-15 rule.
    rows = pd.DataFrame(
        {
            "A_LINENO": range(1, 11),
            "A_AGE": [45, 16, 18, 65, 46, 1, 12, 25, 55, 85],
            "A_EXPRRP": [1, 5, 7, 8, 10, 12, 10, 10, 10, 10],
            "PEPAR1": [4, 1, 0, 10, 0, 2, 0, 9, 10, 0],
            "WSAL_VAL": [80_000, 30_000, 0, 0, 0, 0, 0, 0, 0, 0],
            "SS_VAL": [0, 0, 0, 0, 0, 0, 11_000, 0, 0, 0],
        }
    )
    rows["PTOTVAL"] = rows.WSAL_VAL + rows.SS_VAL
    people = current._prepare_household_people(
        current._precompute_tax_unit_inputs(rows.copy(), current.POLICYENGINE_MODE), 1
    )
    basis = {}
    assignment = current._determine_final_assignments_for_household_policyengine(
        people, 2024, basis_by_person=basis
    )
    assert _heads(people, assignment) == [1] * 10
    assert [basis[p.index] for p in people] == [
        "filer",
        "pointer_qc",
        "code_qc",
        "graph_qr",
        "code10_qr",
        "graph_qc",  # Grandchild through 2, despite code 12.
        "under_15",
        "graph_qr_h",  # Cousins through 4 and 9, overriding code 10.
        "graph_qr",  # Aunt or uncle.
        "graph_qr",  # Grandparent.
    ]


@pytest.mark.parametrize("mode", ["policyengine", "census_documented"])
def test_support_inputs_and_claim_bases_stay_private(mode):
    # L has a caller-owned column with the same name as the support input.
    frame = pd.DataFrame(CASES["L"][0])
    original = frame.copy()
    assignments, units = current.construct_tax_units(frame, year=2024, mode=mode)
    pd.testing.assert_frame_equal(frame, original)
    assert set(assignments.columns) == {
        "TAX_ID",
        "tax_unit_role_input",
        "is_related_to_head_or_spouse",
    }
    assert set(units.columns) == {"TAX_ID", "filing_status_input"}


def test_overlapping_parent_cycles_are_recorded_before_removing_edges():
    from microunit.kinship import KinshipGraph

    # 1 -> 2 -> 3 -> 1 and 2 -> 3 -> 2 share an edge. Dropping just
    # the first cycle would leave 3 -> 2. Line 4 still has parent 3.
    rows = pd.DataFrame(
        {
            "A_LINENO": [1, 2, 3, 4, 5],
            "A_AGE": [50, 43, 40, 12, 30],
            "A_EXPRRP": [2, 12, 12, 12, 12],
            "PEPAR1": [3, 1, 2, 3, 5],
            "PEPAR2": [99, 3, 0, 0, 0],
        }
    )
    for frame in (rows, rows.iloc[::-1]):
        people = current._prepare_household_people(
            current._precompute_tax_unit_inputs(
                frame.copy(), current.POLICYENGINE_MODE
            ),
            1,
        )
        graph = KinshipGraph(people)
        assert graph.dropped_cycles == {(1, 2), (2, 3), (3, 1), (3, 2)}
        assignments = current._determine_final_assignments_for_household_policyengine(
            people, 2024
        )
        assert dict(zip(frame.A_LINENO, _heads(people, assignments), strict=True)) == {
            1: 1,
            2: 2,
            3: 3,
            4: 3,
            5: 5,
        }
