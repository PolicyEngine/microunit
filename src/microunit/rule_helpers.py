"""CPS code vocabulary, age tests and packaged income and earnings limits.

The code helpers describe one person's relationship to the CPS reference
person. PolicyEngine builds household paths in :mod:`microunit.kinship`.
A reference code cannot transfer to the unit claiming that reference person.
Code 10 is a fallback assumption for 152(d)(2)(A)–(G). A more specific path
such as first cousins takes precedence under (H), with no filing-status credit.
Code 11 assumes eligible foster placement. A reported difficulty together
with earnings at or below the annualized substantial gainful activity limit
stands in for disability under 22(e)(3). Enrollment is a proxy for the
five-month student test.

Tax-unit construction ranks qualifying-child claims by filing parent,
estimated AGI and head line, ahead of qualifying-relative claims.
See the README for the joint-return, support and widowhood assumptions.
Map non-CPS relationships to A_EXPRRP before calling construct_tax_units.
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


@cache
def _age_limits() -> dict[str, dict[int, int]]:
    path = resources.files("microunit") / "data" / "dependent_age_limits.yaml"
    with path.open("r", encoding="utf-8") as f:
        parameters = yaml.safe_load(f)
    return {
        name: {start.year: limit for start, limit in parameter["values"].items()}
        for name, parameter in parameters.items()
    }


def qualifying_child_age_test(
    age: int | float,
    is_full_time_student: bool = False,
    is_permanently_disabled: bool = False,
    non_student_age_limit: int | None = None,
    student_age_limit: int | None = None,
    *,
    year: int | None = None,
) -> bool:
    """Use the latest packaged cutoff when callers omit the tax year."""
    if is_permanently_disabled:
        return True
    age_limit = student_age_limit if is_full_time_student else non_student_age_limit
    if age_limit is None:
        limits = _age_limits()["student" if is_full_time_student else "non_student"]
        # Extend the first cutoff back for years before the table starts.
        start = max(
            (y for y in limits if year is None or y <= year), default=min(limits)
        )
        age_limit = limits[start]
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
def _amount_for_year(name: str, year: int) -> float:
    path = resources.files("microunit") / "data" / f"{name}.yaml"
    with path.open("r", encoding="utf-8") as f:
        values = yaml.safe_load(f)["values"]
    amounts = {int(str(period)[:4]): entry["value"] for period, entry in values.items()}
    selected = max((y for y in amounts if y <= year), default=None)
    if selected is None:
        raise ValueError(f"No {name.replace('_', ' ')} configured for {year}.")
    return float(amounts[selected])


def dependent_gross_income_limit(year: int) -> float:
    return _amount_for_year("dependent_gross_income_limit", year)


def substantial_gainful_activity_amount(year: int) -> float:
    """Return SSA's monthly non-blind amount in dollars."""
    return _amount_for_year("substantial_gainful_activity", year)
