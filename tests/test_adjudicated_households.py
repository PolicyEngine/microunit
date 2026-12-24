"""Synthetic 2024 households from the kinship adjudication, by class and seed.

Each class includes its minimized examples and the first original household.
The hub-*-19027 cases are the one household on which the round-9 package
still differed from the oracle over 20,000 seeds: a parent by pointer who is
also a descendant of the claimant's stepsibling.
The expected outcomes include the shared ancestors missed by the oracle in
classes 14–17. In both versions of seed 3693, line 6 claims both 4 and 5
under (H). All dependents in these cases are related. Filing statuses reflect
support for a child filing jointly in class 5, qualifying children outside
(A)–(G) in classes 6 and 18, and a separated head's resident spouse in class 24.
The adjudication assumes a recent death for widowed heads, so we supply
2023 for everyone. Other marital statuses ignore the year.
"""

import pandas as pd
import pytest
from _kinship_households import COLUMNS, ROWS

from microunit import construct_tax_units


def _households():
    rows = pd.DataFrame(list(ROWS), columns=list(COLUMNS)).infer_objects()
    for case, household in rows.groupby("case", sort=False):
        yield pytest.param(household, id=case)


@pytest.mark.parametrize("household", _households())
def test_adjudicated_household(household):
    people = household.drop(columns=["case", "head", "role", "status"]).assign(
        PH_SEQ=1, SPOUSE_DEATH_YEAR=2023
    )
    assignments, units = construct_tax_units(people, year=2024)

    roles = assignments.tax_unit_role_input.str.decode("ascii")
    assert roles.tolist() == household.role.tolist()
    assert assignments.is_related_to_head_or_spouse.all()

    heads = people.A_LINENO[roles == "HEAD"]
    head_by_unit = dict(zip(assignments.TAX_ID.loc[heads.index], heads, strict=True))
    assert assignments.TAX_ID.map(head_by_unit).tolist() == household["head"].tolist()
    statuses = {
        head_by_unit[unit.TAX_ID]: unit.filing_status_input.decode()
        for unit in units.itertuples()
    }
    assert statuses == household.set_index("A_LINENO").status.dropna().to_dict()
