"""Rules-based helpers for tax-unit construction.

These helpers encode the federal dependency and filing rules used to assign
people into tax units: the qualifying-child age test, the
relationship-to-reference-person tests for qualifying children and qualifying
relatives, and the qualifying-relative gross income limit (the personal- and
dependent-exemption amount under IRC 151(d), used by the IRC 152(d)(1)(B)
gross income test).

PolicyEngine combines these code tests with parent pointers. Only the final
reference unit can claim by code. Either spouse can establish kinship for a
couple, but each must meet the relative income and majority support tests for
the same claimant. Keep the pair joint if either passes the child age test
and has a resident parent by pointer. Omit unrelated adults and IRC 152(d)(3)
multiple-support agreements.

Filing parents take priority. Among other eligible adults, the model favors
the dependent parent's claimant without comparing incomes under IRC
152(c)(4)(A)(ii). The parent can establish kinship by a pointer to or from
a filer, or by code 5, 7, 8, 9 or 11 if the reference person is a filer.
This kinship counts for relatedness and head of household. A non-parent's
qualifying child must be younger than a filer unless permanently disabled.
If the age rules fail, check relative income and majority support instead.

Minors who cannot follow a dependent parent can still join the final reference
unit by qualifying-child code or, under 15, with a qualifying-relative code
and gross income below the limit. Only the no-parent branch uses the ages
15–17 relative fallback or checks qualifying-child self-support. The model
excludes SSI and public assistance from that contribution but counts the
claimant's own benefits toward support they provide, extending Publication
501's TANF treatment to SSI, which it does not name.

For surviving-spouse status, a widowed head needs a dependent son, daughter
or stepchild of any age by pointer to a filer or code 5 for a reference head.
Foster children and a grandchild relationship alone do not qualify.

The CPS relationship codes mirror the Census ``A_EXPRRP`` recode used in the
ASEC. Consumers that start from a different relationship coding (for example
ACS ``RELSHIPP``) are expected to map onto these codes before calling
:func:`microunit.construct_tax_units`.

The gross income limit is read from package data
(``data/dependent_gross_income_limit.yaml``) so the package is self-contained
and does not depend on ``policyengine-us`` being installed.
"""

from __future__ import annotations

from enum import IntEnum
from functools import cache
from importlib import resources

import yaml


class CPSRelationshipCode(IntEnum):
    """CPS ASEC relationship-to-reference-person recode (``A_EXPRRP``)."""

    REFERENCE_PERSON_WITH_RELATIVES = 1
    REFERENCE_PERSON_WITHOUT_RELATIVES = 2
    HUSBAND = 3
    WIFE = 4
    OWN_CHILD = 5
    GRANDCHILD = 7
    PARENT = 8
    SIBLING = 9
    OTHER_RELATIVE = 10
    FOSTER_CHILD = 11
    NONRELATIVE_WITH_RELATIVES = 12
    PARTNER_OR_ROOMMATE = 13
    NONRELATIVE_WITHOUT_RELATIVES = 14


REFERENCE_PERSON_CODES = frozenset(
    {
        CPSRelationshipCode.REFERENCE_PERSON_WITH_RELATIVES,
        CPSRelationshipCode.REFERENCE_PERSON_WITHOUT_RELATIVES,
    }
)

REFERENCE_SPOUSE_CODES = frozenset(
    {
        CPSRelationshipCode.HUSBAND,
        CPSRelationshipCode.WIFE,
    }
)

# Census CPS Subject Definitions include stepchildren and adopted children in "own children".
REFERENCE_OWN_OR_FOSTER_CHILD_CODES = frozenset(
    {
        CPSRelationshipCode.OWN_CHILD,
        CPSRelationshipCode.FOSTER_CHILD,
    }
)

REFERENCE_QUALIFYING_CHILD_CODES = frozenset(
    {
        CPSRelationshipCode.OWN_CHILD,
        CPSRelationshipCode.GRANDCHILD,
        CPSRelationshipCode.SIBLING,
        CPSRelationshipCode.FOSTER_CHILD,
    }
)

REFERENCE_QUALIFYING_RELATIVE_CODES = frozenset(
    {
        CPSRelationshipCode.OWN_CHILD,
        CPSRelationshipCode.GRANDCHILD,
        CPSRelationshipCode.PARENT,
        CPSRelationshipCode.SIBLING,
        CPSRelationshipCode.OTHER_RELATIVE,
        CPSRelationshipCode.FOSTER_CHILD,
    }
)


def qualifying_child_age_test(
    age: int | float,
    is_full_time_student: bool = False,
    is_permanently_disabled: bool = False,
    non_student_age_limit: int = 19,
    student_age_limit: int = 24,
) -> bool:
    if is_permanently_disabled:
        return True
    age_limit = student_age_limit if is_full_time_student else non_student_age_limit
    return float(age) < age_limit


def _relationship_from_code(relationship_code: int | None):
    if relationship_code is None:
        return None
    try:
        return CPSRelationshipCode(int(relationship_code))
    except ValueError:
        return None


def reference_relationship_allows_qualifying_child(
    relationship_code: int | None,
) -> bool:
    relationship = _relationship_from_code(relationship_code)
    return relationship in REFERENCE_QUALIFYING_CHILD_CODES


def reference_relationship_allows_qualifying_relative(
    relationship_code: int | None,
) -> bool:
    """Check the reference-person code only. Parent pointers are checked separately."""
    relationship = _relationship_from_code(relationship_code)
    return relationship in REFERENCE_QUALIFYING_RELATIVE_CODES


def related_to_head_or_spouse(relationship_code: int | None) -> bool:
    relationship = _relationship_from_code(relationship_code)
    return relationship in (
        REFERENCE_PERSON_CODES
        | REFERENCE_SPOUSE_CODES
        | REFERENCE_QUALIFYING_RELATIVE_CODES
    )


@cache
def _gross_income_limit_values() -> dict:
    parameter_path = (
        resources.files("microunit") / "data" / "dependent_gross_income_limit.yaml"
    )
    with parameter_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["values"]


@cache
def dependent_gross_income_limit(year: int) -> float:
    values = _gross_income_limit_values()

    def _period_year(period) -> int:
        if hasattr(period, "year"):
            return int(period.year)
        return int(str(period)[:4])

    applicable_years = sorted(
        _period_year(period) for period in values if _period_year(period) <= year
    )
    if not applicable_years:
        raise ValueError(f"No dependent gross income limit configured for {year}.")

    selected_year = applicable_years[-1]
    for period, entry in values.items():
        if _period_year(period) == selected_year:
            return float(entry["value"])
    raise ValueError(f"No dependent gross income limit configured for {year}.")
