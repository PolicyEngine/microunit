"""Construct tax units from household relationships and income.

PolicyEngine prioritizes filing parents. If several other adults could claim
a child, the model favors the dependent parent's claimant without comparing
incomes under IRC 152(c)(4)(A)(ii). A dependent parent can establish kinship
through pointers in either direction with a filer or through codes 5, 7, 8,
9 or 11 when the reference person files. This counts for relatedness and
the qualifying-child test for head of household. A non-parent's qualifying
child must be younger than a filer unless permanently disabled. If the age
rules fail, the same kinship can support a qualifying-relative claim.

Only the final reference unit can claim by the child's code. Try that unit
for minors who cannot follow a dependent parent, first as qualifying children,
then under 15 with a relative code and gross income below the limit. Only
children without a resident parent face the qualifying-child self-support
test or use the ages 15–17 qualifying-relative fallback.

For a couple, either spouse establishes kinship and both must pass the relative
income and majority support tests for one claimant. Keep them joint if either
meets the child age test and has a resident parent by pointer.

The family pool includes SSI and public assistance. Exclude them from a child's
own contribution but count a claimant's own benefits as support they provide.
This extends Publication 501's TANF treatment to SSI, which it does not name.

Widowed heads need a dependent son, daughter or stepchild of any age for
surviving-spouse status. Use parent pointers to filers or code 5 for a reference
head. Exclude foster children and grandchild status alone. Census mode uses a
separate assignment process without PolicyEngine support tests.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microunit.rule_helpers import (
    REFERENCE_OWN_OR_FOSTER_CHILD_CODES,
    REFERENCE_PERSON_CODES,
    CPSRelationshipCode,
    dependent_gross_income_limit,
    qualifying_child_age_test,
    reference_relationship_allows_qualifying_child,
    reference_relationship_allows_qualifying_relative,
)
from microunit.rule_helpers import (
    related_to_head_or_spouse as reference_related_to_head_or_spouse,
)

HEAD = "HEAD"
SPOUSE = "SPOUSE"
DEPENDENT = "DEPENDENT"

POLICYENGINE_MODE = "policyengine"
CENSUS_DOCUMENTED_MODE = "census_documented"
SUPPORTED_TAX_UNIT_CONSTRUCTION_MODES = frozenset(
    {
        POLICYENGINE_MODE,
        CENSUS_DOCUMENTED_MODE,
    }
)
DISABILITY_FLAGS = (
    "PEDISDRS",
    "PEDISEAR",
    "PEDISEYE",
    "PEDISOUT",
    "PEDISPHY",
    "PEDISREM",
)
_GROSS_INCOME_COLUMN = "_tax_unit_gross_income"
_CLAIMANT_INCOME_COLUMN = "_tax_unit_claimant_income"
_TOTAL_MONEY_INCOME_COLUMN = "_tax_unit_total_money_income"
_SUPPORT_INCOME_COLUMN = "_tax_unit_support_income"
_HAS_DISABILITY_COLUMN = "_tax_unit_has_disability"
_IS_FULL_TIME_STUDENT_COLUMN = "_tax_unit_is_full_time_student"


@dataclass(frozen=True)
class _HouseholdPerson:
    index: int
    household_id: int
    line_no: int
    age: int
    relationship_code: int | None
    marital_status: int
    spouse_line: int | None
    parent_lines: tuple[int, ...]
    gross_income: float
    claimant_income: float
    total_money_income: float
    family_support_income: int
    own_support_income: int
    is_full_time_student: bool
    is_permanently_disabled: bool

    @property
    def starts_base_unit(self) -> bool:
        return self.age >= 18 or self.marital_status in {1, 2, 3, 4, 5, 6}

    @property
    def married_spouse_present(self) -> bool:
        return self.marital_status in {1, 2} and self.spouse_line is not None


@dataclass
class _BaseTaxUnit:
    key: tuple
    household_id: int
    head_index: int
    spouse_index: int | None = None
    claimant_lines: tuple[int, ...] = ()
    claimant_income: float = 0.0
    total_money_income: float = 0.0
    head_age: int = 0


def _to_optional_positive_int(value) -> int | None:
    if pd.isna(value):
        return None
    value = int(value)
    return value if value > 0 else None


def _to_optional_parent_line(value) -> int | None:
    if pd.isna(value):
        return None
    value = int(value)
    return value if value > 0 else None


def _numeric_array(
    person: pd.DataFrame,
    column: str,
    *,
    default: float = 0,
) -> np.ndarray:
    if column not in person:
        return np.full(len(person), default, dtype=float)
    series = person[column]
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy(dtype=float, copy=False)
    else:
        values = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=float,
            copy=False,
        )
    return np.nan_to_num(values, nan=default)


def _positive_series(person: pd.DataFrame, column: str) -> np.ndarray:
    values = _numeric_array(person, column)
    return np.maximum(values, 0)


def estimate_dependent_gross_income(person: pd.DataFrame) -> np.ndarray:
    return (
        _positive_series(person, "WSAL_VAL")
        + _positive_series(person, "SEMP_VAL")
        + _positive_series(person, "FRSE_VAL")
        + _positive_series(person, "INT_VAL")
        + _positive_series(person, "DIV_VAL")
        + _positive_series(person, "RNT_VAL")
        + _positive_series(person, "CAP_VAL")
        + _positive_series(person, "UC_VAL")
        + _positive_series(person, "OI_VAL")
        + _positive_series(person, "ANN_VAL")
        + _positive_series(person, "PNSN_VAL")
    )


def _estimate_claimant_income(person: pd.DataFrame) -> np.ndarray:
    return estimate_dependent_gross_income(person) + _positive_series(person, "SS_VAL")


def _support_incomes(
    total: float, ssi: float, assistance: float, has_total: bool
) -> tuple[int, int]:
    """Return family and own contributions in half-cents for exact spouse splits."""
    # Convert each dollar amount to integer cents once, before any pooling.
    cents = round(float(total) * 100)
    benefits = round(float(ssi) * 100) + round(float(assistance) * 100)
    if has_total:
        return 2 * max(0, cents), 2 * max(0, cents - benefits)
    # The fallback already excludes both benefits.
    return 2 * (cents + benefits), 2 * cents


def _has_disability(person: pd.DataFrame) -> np.ndarray:
    has_disability = np.zeros(len(person), dtype=bool)
    for flag in DISABILITY_FLAGS:
        if flag in person:
            has_disability |= _numeric_array(person, flag) == 1
    return has_disability


def _is_full_time_student(person: pd.DataFrame) -> np.ndarray:
    enrolled_values = _numeric_array(person, "A_ENRLW")
    full_time_values = _numeric_array(person, "A_FTPT")
    school_level_values = _numeric_array(person, "A_HSCOL")
    # Limit this to tax-unit construction: CPS TAX_ID behavior treats current
    # high-school or college enrollment as strong student evidence for young
    # adults even when the full-time flag is absent or part-time.
    return ((enrolled_values == 1) & (full_time_values == 1)) | (
        (enrolled_values == 1) & np.isin(school_level_values, [1, 2])
    )


def _precompute_tax_unit_inputs(person: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == POLICYENGINE_MODE:
        duplicates = set(person.columns[person.columns.duplicated()]) & {
            "PTOTVAL",
            "SSI_VAL",
            "PAW_VAL",
        }
        if duplicates:
            raise ValueError(
                "Duplicate support columns: " + ", ".join(sorted(duplicates))
            )
    gross_income = estimate_dependent_gross_income(person)
    person[_GROSS_INCOME_COLUMN] = gross_income
    person[_CLAIMANT_INCOME_COLUMN] = gross_income + _positive_series(person, "SS_VAL")
    total_money_income = (
        _numeric_array(person, "PTOTVAL")
        if "PTOTVAL" in person
        else person[_CLAIMANT_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
    )
    person[_TOTAL_MONEY_INCOME_COLUMN] = total_money_income
    if mode == POLICYENGINE_MODE:
        has_total = "PTOTVAL" in person
        person[_SUPPORT_INCOME_COLUMN] = [
            _support_incomes(total, ssi, assistance, has_total)
            for total, ssi, assistance in zip(
                total_money_income,
                _positive_series(person, "SSI_VAL"),
                _positive_series(person, "PAW_VAL"),
                strict=True,
            )
        ]
    person[_HAS_DISABILITY_COLUMN] = _has_disability(person)
    person[_IS_FULL_TIME_STUDENT_COLUMN] = _is_full_time_student(person)
    return person


def _prepare_household_people(
    household: pd.DataFrame,
    household_id: int,
) -> list[_HouseholdPerson]:
    gross_income = (
        household[_GROSS_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
        if _GROSS_INCOME_COLUMN in household
        else estimate_dependent_gross_income(household)
    )
    claimant_income = (
        household[_CLAIMANT_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
        if _CLAIMANT_INCOME_COLUMN in household
        else _estimate_claimant_income(household)
    )
    total_money_income = (
        household[_TOTAL_MONEY_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
        if _TOTAL_MONEY_INCOME_COLUMN in household
        else _numeric_array(household, "PTOTVAL")
        if "PTOTVAL" in household
        else claimant_income.copy()
    )
    has_disability = (
        household[_HAS_DISABILITY_COLUMN].to_numpy(dtype=bool, copy=False)
        if _HAS_DISABILITY_COLUMN in household
        else _has_disability(household)
    )
    is_full_time_student = (
        household[_IS_FULL_TIME_STUDENT_COLUMN].to_numpy(dtype=bool, copy=False)
        if _IS_FULL_TIME_STUDENT_COLUMN in household
        else _is_full_time_student(household)
    )
    people = []
    for row_number, (index, row) in enumerate(household.iterrows()):
        line_no = int(row["A_LINENO"])
        parent_lines = tuple(
            parent
            for parent in (
                _to_optional_parent_line(row.get("PEPAR1", 0)),
                _to_optional_parent_line(row.get("PEPAR2", 0)),
            )
            if parent is not None
        )
        relationship_code = row.get("A_EXPRRP")
        if pd.isna(relationship_code):
            relationship_code = None
        else:
            relationship_code = int(relationship_code)
        family_income, own_income = row.get(_SUPPORT_INCOME_COLUMN, (0, 0))
        people.append(
            _HouseholdPerson(
                index=index,
                household_id=household_id,
                line_no=line_no,
                age=int(row["A_AGE"]),
                relationship_code=relationship_code,
                marital_status=int(row.get("A_MARITL", 7)),
                spouse_line=_to_optional_positive_int(row.get("A_SPOUSE", 0)),
                parent_lines=parent_lines,
                gross_income=float(gross_income[row_number]),
                claimant_income=float(claimant_income[row_number]),
                total_money_income=float(total_money_income[row_number]),
                family_support_income=family_income,
                own_support_income=own_income,
                is_full_time_student=bool(is_full_time_student[row_number]),
                is_permanently_disabled=bool(has_disability[row_number]),
            )
        )
    return people


def _choose_pair_head(
    person_a: _HouseholdPerson,
    person_b: _HouseholdPerson,
) -> tuple[_HouseholdPerson, _HouseholdPerson]:
    if person_a.relationship_code in {code.value for code in REFERENCE_PERSON_CODES}:
        return person_a, person_b
    if person_b.relationship_code in {code.value for code in REFERENCE_PERSON_CODES}:
        return person_b, person_a
    if person_a.age != person_b.age:
        return (
            (person_a, person_b)
            if person_a.age > person_b.age
            else (person_b, person_a)
        )
    return (
        (person_a, person_b)
        if person_a.line_no < person_b.line_no
        else (person_b, person_a)
    )


def _single_tax_unit(person: _HouseholdPerson) -> _BaseTaxUnit:
    return _BaseTaxUnit(
        key=("single", person.line_no),
        household_id=person.household_id,
        head_index=person.index,
        claimant_lines=(person.line_no,),
        claimant_income=person.claimant_income,
        total_money_income=person.total_money_income,
        head_age=person.age,
    )


def _build_base_tax_units(
    people: list[_HouseholdPerson],
) -> tuple[dict[tuple, _BaseTaxUnit], dict[int, tuple], tuple | None]:
    by_line = {person.line_no: person for person in people}
    paired_indices: set[int] = set()
    units: dict[tuple, _BaseTaxUnit] = {}
    base_unit_by_person: dict[int, tuple] = {}
    reference_unit_key: tuple | None = None

    married_pairs: set[tuple[int, int]] = set()
    for person in people:
        if not person.married_spouse_present:
            continue
        spouse = by_line.get(person.spouse_line)
        if (
            spouse is None
            or spouse.index == person.index
            or not spouse.married_spouse_present
        ):
            continue
        married_pairs.add(tuple(sorted((person.line_no, spouse.line_no))))

    for line_a, line_b in sorted(married_pairs):
        person_a = by_line[line_a]
        person_b = by_line[line_b]
        head, spouse = _choose_pair_head(person_a, person_b)
        key = ("pair", min(line_a, line_b), max(line_a, line_b))
        unit = _BaseTaxUnit(
            key=key,
            household_id=head.household_id,
            head_index=head.index,
            spouse_index=spouse.index,
            claimant_lines=(head.line_no, spouse.line_no),
            claimant_income=head.claimant_income + spouse.claimant_income,
            total_money_income=head.total_money_income + spouse.total_money_income,
            head_age=head.age,
        )
        units[key] = unit
        paired_indices.update({head.index, spouse.index})
        base_unit_by_person[head.index] = key
        base_unit_by_person[spouse.index] = key
        if head.relationship_code in {
            code.value for code in REFERENCE_PERSON_CODES
        } or spouse.relationship_code in {
            code.value for code in REFERENCE_PERSON_CODES
        }:
            reference_unit_key = key

    for person in people:
        if person.index in paired_indices or not person.starts_base_unit:
            continue
        unit = _single_tax_unit(person)
        units[unit.key] = unit
        base_unit_by_person[person.index] = unit.key
        if person.relationship_code in {code.value for code in REFERENCE_PERSON_CODES}:
            reference_unit_key = unit.key

    return units, base_unit_by_person, reference_unit_key


def _unit_income_score(
    unit_key: tuple,
    base_units: dict[tuple, _BaseTaxUnit],
) -> tuple[float, int, int]:
    unit = base_units[unit_key]
    return (
        unit.claimant_income,
        unit.head_age,
        -unit.claimant_lines[0],
    )


def _choose_best_parent_unit_by_total_money_income(
    candidate_units: list[tuple],
    base_units: dict[tuple, _BaseTaxUnit],
) -> tuple | None:
    if not candidate_units:
        return None
    return max(
        candidate_units,
        key=lambda key: (
            base_units[key].total_money_income,
            base_units[key].claimant_income,
            base_units[key].head_age,
            -base_units[key].claimant_lines[0],
        ),
    )


def _choose_main_filing_unit(
    base_units: dict[tuple, _BaseTaxUnit],
    reference_unit_key: tuple | None,
) -> tuple | None:
    if reference_unit_key in base_units:
        return reference_unit_key
    if not base_units:
        return None
    return max(
        base_units,
        key=lambda key: (
            base_units[key].total_money_income,
            base_units[key].claimant_income,
            base_units[key].head_age,
            -base_units[key].claimant_lines[0],
        ),
    )


def _provides_majority_support(
    person_income: int,
    unit_income: int,
    family_income: int,
    family_size: int,
) -> bool:
    """Does the unit pay strictly more than half of one person's support?"""
    if family_income <= person_income:
        return False
    # With s = Y/n, the unit pays max(s - y, 0) * U / (Y - y).
    # Cross-multiply the comparison with s/2 to keep exact halves at the cutoff.
    gap_times_size = family_income - family_size * person_income
    return 2 * gap_times_size * unit_income > family_income * (
        family_income - person_income
    )


def _family_support_inputs(
    people: list[_HouseholdPerson],
    base_units: dict[tuple, _BaseTaxUnit],
) -> tuple[dict[int, int], dict[int, tuple[int, int]]]:
    """Return each line's own income and its connected family's income and size."""
    reference = next(
        (p.line_no for p in people if p.relationship_code in REFERENCE_PERSON_CODES),
        None,
    )
    income = {p.line_no: p.family_support_income for p in people}
    neighbors = {p.line_no: set() for p in people}
    for person in people:
        links = set(person.parent_lines)
        if person.spouse_line is not None:
            links.add(person.spouse_line)
        if reference is not None and person.relationship_code in range(1, 12):
            links.add(reference)
        for line in links & neighbors.keys():
            neighbors[person.line_no].add(line)
            neighbors[line].add(person.line_no)

    for unit in base_units.values():
        if unit.spouse_index is not None:
            head, spouse = unit.claimant_lines
            income[head] = income[spouse] = (income[head] + income[spouse]) // 2

    families = {}
    for line in neighbors:
        if line in families:
            continue
        family = set()
        pending = [line]
        while pending:
            member = pending.pop()
            if member not in family:
                family.add(member)
                pending.extend(neighbors[member] - family)
        totals = (sum(income[i] for i in family), len(family))
        for member in family:
            families[member] = totals
    return income, families


def _child_age_test(person: _HouseholdPerson) -> bool:
    return qualifying_child_age_test(
        age=person.age,
        is_full_time_student=person.is_full_time_student,
        is_permanently_disabled=person.is_permanently_disabled,
    )


class _DependencyRules:
    """Evaluate a claim against the actual filers, using one family income pool."""

    def __init__(
        self,
        people: list[_HouseholdPerson],
        base_units: dict[tuple, _BaseTaxUnit],
        year: int,
    ) -> None:
        self.by_line = {p.line_no: p for p in people}
        self.income, self.families = _family_support_inputs(people, base_units)
        self.year = year

    def kin_through_parent(
        self,
        person: _HouseholdPerson,
        unit: _BaseTaxUnit,
        dependent_lines: Collection[int],
    ) -> bool:
        """Check IRC 152(c)(2) through a parent claimed by these filers."""
        for line in person.parent_lines:
            if line not in dependent_lines:
                continue
            parent = self.by_line[line]
            for i in unit.claimant_lines:
                filer = self.by_line[i]
                # The filer is a grandparent or shares the child's parent.
                if i in parent.parent_lines or line in filer.parent_lines:
                    return True
                # A reference person who is a dependent cannot supply this link.
                if filer.relationship_code in REFERENCE_PERSON_CODES and (
                    reference_relationship_allows_qualifying_child(
                        parent.relationship_code
                    )
                    or parent.relationship_code == CPSRelationshipCode.PARENT
                ):
                    return True
        return False

    def child_age_for_filers(
        self, person: _HouseholdPerson, unit: _BaseTaxUnit
    ) -> bool:
        return _child_age_test(person) and (
            person.is_permanently_disabled
            or any(person.age < self.by_line[i].age for i in unit.claimant_lines)
        )

    def reference_child(self, person: _HouseholdPerson, unit: _BaseTaxUnit) -> bool:
        if not (
            reference_relationship_allows_qualifying_child(person.relationship_code)
            and self.child_age_for_filers(person, unit)
        ):
            return False
        # Only the no-parent branch tests the child's own support.
        if any(i in self.by_line for i in person.parent_lines):
            return True
        total, size = self.families[person.line_no]
        return 2 * size * person.own_support_income <= total

    def relative(
        self,
        lines: tuple[int, ...],
        unit: _BaseTaxUnit,
        is_reference: bool,
        *,
        kin_through_parent: bool = False,
    ) -> bool:
        """Either spouse can establish kinship. Both must pass income and support."""
        relatives = [self.by_line[i] for i in lines]
        if len(lines) == 2 and any(
            _child_age_test(p) and any(i in self.by_line for i in p.parent_lines)
            for p in relatives
        ):
            # We cannot observe whether this couple actually files jointly.
            return False
        filers = unit.claimant_lines
        related = (
            kin_through_parent
            or any(i in filers for p in relatives for i in p.parent_lines)
            or any(i in lines for j in filers for i in self.by_line[j].parent_lines)
            or (
                is_reference
                and any(
                    reference_relationship_allows_qualifying_relative(
                        p.relationship_code
                    )
                    for p in relatives
                )
            )
        )
        if not related:
            return False
        unit_income = sum(self.income[i] for i in filers)
        return all(
            p.gross_income < dependent_gross_income_limit(self.year)
            and _provides_majority_support(
                self.income[p.line_no], unit_income, *self.families[p.line_no]
            )
            for p in relatives
        )


def _qualifying_relative_claims(
    rules: _DependencyRules,
    units: dict[tuple, _BaseTaxUnit],
    reference: tuple | None,
) -> dict[tuple, tuple]:
    # A majority of one person's support requires more than half of family
    # income. At most one unit can qualify, and it cannot itself be claimed here.
    claims = {}
    for key, unit in units.items():
        for other, claimant in units.items():
            if other != key and rules.relative(
                unit.claimant_lines, claimant, other == reference
            ):
                claims[key] = other
                break
    return claims


def _is_surviving_spouse_child(
    dependent: _HouseholdPerson, head: _HouseholdPerson, claimant_lines: set[int]
) -> bool:
    """A dependent son, daughter or stepchild of any age under IRC 2(a)(1)(B)."""
    return dependent.relationship_code != CPSRelationshipCode.FOSTER_CHILD and (
        not claimant_lines.isdisjoint(dependent.parent_lines)
        or (
            head.relationship_code in REFERENCE_PERSON_CODES
            and dependent.relationship_code == CPSRelationshipCode.OWN_CHILD
        )
    )


def _determine_final_assignments_for_household_policyengine(
    people: list[_HouseholdPerson],
    year: int,
) -> tuple[dict[int, tuple], dict[int, str], dict[tuple, str], dict[int, bool]]:
    base_units, base_unit_by_person, reference_unit_key = _build_base_tax_units(people)
    person_by_index = {person.index: person for person in people}
    rules = _DependencyRules(people, base_units, year)
    person_by_line = rules.by_line

    def _filing_parent_unit(
        person: _HouseholdPerson, filers: dict[tuple, _BaseTaxUnit]
    ) -> tuple | None:
        # Filing parents take priority over anyone who claims a dependent
        # parent. Either spouse can be the parent.
        if not person.parent_lines:
            return None
        candidates = (
            key
            for key, unit in filers.items()
            if unit.head_index != person.index
            and any(line in person.parent_lines for line in unit.claimant_lines)
        )
        return max(
            candidates, key=lambda k: _unit_income_score(k, filers), default=None
        )

    # Only age-eligible children leave the initial filer pool. Keep the
    # other pointers for possible relative claims through a dependent parent.
    base_unit_by_line = {
        line: key for key, unit in base_units.items() for line in unit.claimant_lines
    }
    parent_units = {}
    remaining = dict(base_units)
    for person in sorted(people, key=lambda item: (item.age, item.line_no)):
        key = base_unit_by_person.get(person.index)
        if key is None or base_units[key].spouse_index is not None:
            continue
        parents = {
            line: base_unit_by_line[line]
            for line in person.parent_lines
            if line in base_unit_by_line and line != person.line_no
        }
        if not parents:
            continue
        parent_units[key] = parents
        if _child_age_test(person) and any(p in remaining for p in parents.values()):
            del remaining[key]

    def _can_follow(
        person: _HouseholdPerson,
        unit: _BaseTaxUnit,
        reference: tuple | None,
        dependent_lines: Collection[int],
    ) -> bool:
        kin = rules.kin_through_parent(person, unit, dependent_lines)
        if kin and rules.child_age_for_filers(person, unit):
            return True
        if unit.key == reference and rules.reference_child(person, unit):
            return True
        return rules.relative(
            (person.line_no,), unit, unit.key == reference, kin_through_parent=kin
        )

    def _reference_minor(person: _HouseholdPerson, unit: _BaseTaxUnit) -> bool:
        if person.age >= 18:
            return False
        if rules.reference_child(person, unit):
            return True
        has_resident_parent = any(i in person_by_line for i in person.parent_lines)
        if not has_resident_parent and reference_relationship_allows_qualifying_child(
            person.relationship_code
        ):
            # The fallback cannot bypass a no-parent child's self-support test.
            return False
        if person.age < 15:
            return not person.parent_lines or (
                reference_relationship_allows_qualifying_relative(
                    person.relationship_code
                )
                and person.gross_income < dependent_gross_income_limit(year)
            )
        return not has_resident_parent and rules.relative((person.line_no,), unit, True)

    def _nonparent_claimant(
        person: _HouseholdPerson,
        dependent_parents: dict[int, tuple],
        filers: dict[tuple, _BaseTaxUnit],
        reference: tuple | None,
    ) -> tuple | None:
        # Try both parents' claimants in pointer order before the reference
        # fallback. A provisional reference holder may itself have been claimed.
        for line, key in dependent_parents.items():
            if key in filers and _can_follow(person, filers[key], reference, (line,)):
                return key
        if reference in filers and _reference_minor(person, filers[reference]):
            return reference
        return None

    def _settle_claims(
        reference: tuple | None,
    ) -> tuple[dict[tuple, tuple], dict[tuple, _BaseTaxUnit]]:
        survivors = dict(remaining)
        claims = {}
        if reference is not None:
            for key, unit in list(survivors.items()):
                if key == reference or unit.spouse_index is not None:
                    continue
                head = person_by_index[unit.head_index]
                if not any(
                    i in person_by_line for i in head.parent_lines
                ) and rules.reference_child(head, base_units[reference]):
                    claims[key] = reference
                    del survivors[key]

        relatives = _qualifying_relative_claims(rules, survivors, reference)
        for key in relatives:
            del survivors[key]
        claims.update(relatives)

        # Revisit parents first. Preserve direct relative claims, then check
        # whether a dependent parent establishes kinship for an unclaimed adult.
        for key, parents in reversed(parent_units.items()):
            if key in claims:
                continue
            person = person_by_index[base_units[key].head_index]
            if key not in remaining:
                parent = _filing_parent_unit(person, survivors)
                if parent is not None:
                    claims[key] = parent
                    continue
            dependent_parents = {
                line: claims[p]
                for line, p in parents.items()
                if p in claims and claims[p] != key
            }
            claimant = _nonparent_claimant(
                person, dependent_parents, survivors, reference
            )
            if claimant is None:
                survivors[key] = base_units[key]
            else:
                claims[key] = claimant
                survivors.pop(key, None)
        return claims, survivors

    reference = reference_unit_key
    if reference in parent_units and reference not in remaining:
        person = person_by_index[base_units[reference].head_index]
        reference = _filing_parent_unit(person, remaining) or reference
    # Recompute code claims whenever the reference person changes units.
    # If conflicting pointers and codes imply a cycle, retain only pointer
    # claims for the base units.
    tried = set()
    while reference not in tried:
        tried.add(reference)
        claims, survivors = _settle_claims(reference)
        holder = claims.get(reference_unit_key, reference_unit_key)
        if holder == reference:
            break
        reference = holder
    else:
        claims, survivors = _settle_claims(None)
    reference_unit_key = claims.get(reference_unit_key, reference_unit_key)

    final_unit_key_by_person: dict[int, tuple] = {}
    roles_by_person: dict[int, str] = {}
    for index, key in base_unit_by_person.items():
        final_unit_key_by_person[index] = claims.get(key, key)
        if key in claims:
            roles_by_person[index] = DEPENDENT
        elif index == base_units[key].spouse_index:
            roles_by_person[index] = SPOUSE
        else:
            roles_by_person[index] = HEAD

    def _assign_minor(person: _HouseholdPerson) -> None:
        if person.index in final_unit_key_by_person:
            return
        # Start independent and visit parents first, including teen parents.
        final_unit_key_by_person[person.index] = ("single", person.line_no)
        roles_by_person[person.index] = HEAD
        parents = [
            person_by_line[i] for i in person.parent_lines if i in person_by_line
        ]
        for parent in parents:
            _assign_minor(parent)
        claimant = _filing_parent_unit(person, survivors)
        if claimant is None:
            dependent_parents = {
                parent.line_no: final_unit_key_by_person[parent.index]
                for parent in parents
                if roles_by_person[parent.index] == DEPENDENT
            }
            claimant = _nonparent_claimant(
                person, dependent_parents, survivors, reference_unit_key
            )
        if claimant is None:
            # An independent teen can be a filing parent without having
            # started a base unit.
            unit = _single_tax_unit(person)
            survivors[unit.key] = unit
            return
        final_unit_key_by_person[person.index] = claimant
        roles_by_person[person.index] = DEPENDENT

    for person in people:
        _assign_minor(person)

    related_to_head_or_spouse: dict[int, bool] = {}
    head_spouse_lines_by_unit: dict[tuple, set[int]] = {}
    for person_index, unit_key in final_unit_key_by_person.items():
        role = roles_by_person[person_index]
        if role in {HEAD, SPOUSE}:
            head_spouse_lines_by_unit.setdefault(unit_key, set()).add(
                person_by_index[person_index].line_no
            )

    filing_status_by_unit: dict[tuple, str] = {}
    unit_members: dict[tuple, list[_HouseholdPerson]] = {}
    for person_index, unit_key in final_unit_key_by_person.items():
        unit_members.setdefault(unit_key, []).append(person_by_index[person_index])

    for unit_key, members in unit_members.items():
        roles = {person.index: roles_by_person[person.index] for person in members}
        has_spouse = any(role == SPOUSE for role in roles.values())
        head = next(person for person in members if roles[person.index] == HEAD)
        claimant_lines = head_spouse_lines_by_unit.get(unit_key, {head.line_no})
        claimant_parents = {
            parent for i in claimant_lines for parent in person_by_line[i].parent_lines
        }
        dependent_lines = {p.line_no for p in members if roles[p.index] == DEPENDENT}
        kin_through_parent = {
            p.index
            for p in members
            if roles[p.index] == DEPENDENT
            and rules.kin_through_parent(p, survivors[unit_key], dependent_lines)
        }

        for person in members:
            if roles[person.index] in {HEAD, SPOUSE}:
                related_to_head_or_spouse[person.index] = True
                continue
            # Claimed couples establish kinship through either spouse.
            original_unit = base_units.get(base_unit_by_person.get(person.index))
            related_to_head_or_spouse[person.index] = (
                (original_unit is not None and original_unit.spouse_index is not None)
                or person.index in kin_through_parent
                or person.line_no in claimant_parents
                or any(
                    parent_line in claimant_lines for parent_line in person.parent_lines
                )
                or reference_related_to_head_or_spouse(person.relationship_code)
            )

        if has_spouse:
            filing_status_by_unit[unit_key] = "JOINT"
            continue

        if head.marital_status == 6:
            # IRC 7703(b) requires a dependent child under 152(f)(1), regardless of age.
            head_is_reference = head.relationship_code in REFERENCE_PERSON_CODES
            has_dependent_child = any(
                not claimant_lines.isdisjoint(person.parent_lines)
                or (
                    head_is_reference
                    and person.relationship_code in REFERENCE_OWN_OR_FOSTER_CHILD_CODES
                )
                for person in members
                if roles[person.index] == DEPENDENT
            )
            filing_status_by_unit[unit_key] = (
                "HEAD_OF_HOUSEHOLD" if has_dependent_child else "SEPARATE"
            )
            continue

        has_qualifying_child = any(
            roles[person.index] == DEPENDENT
            and (
                (
                    not claimant_lines.isdisjoint(person.parent_lines)
                    and _child_age_test(person)
                )
                or (
                    person.index in kin_through_parent
                    and rules.child_age_for_filers(person, survivors[unit_key])
                )
                or (
                    unit_key == reference_unit_key
                    and rules.reference_child(person, survivors[unit_key])
                )
            )
            for person in members
        )
        has_qualifying_relative = any(
            roles[person.index] == DEPENDENT
            and related_to_head_or_spouse[person.index]
            and person.gross_income < dependent_gross_income_limit(year)
            for person in members
        )
        has_head_of_household_person = has_qualifying_child or has_qualifying_relative

        # The death year is unobserved. Use marital status 4 as the proxy.
        if head.marital_status == 4 and any(
            roles[person.index] == DEPENDENT
            and _is_surviving_spouse_child(person, head, claimant_lines)
            for person in members
        ):
            filing_status_by_unit[unit_key] = "SURVIVING_SPOUSE"
        elif has_head_of_household_person:
            filing_status_by_unit[unit_key] = "HEAD_OF_HOUSEHOLD"
        else:
            filing_status_by_unit[unit_key] = "SINGLE"

    return (
        final_unit_key_by_person,
        roles_by_person,
        filing_status_by_unit,
        related_to_head_or_spouse,
    )


def _determine_final_assignments_for_household_census_documented(
    people: list[_HouseholdPerson],
    year: int,
) -> tuple[dict[int, tuple], dict[int, str], dict[tuple, str], dict[int, bool]]:
    del year
    # Follow the publicly documented Census tax-model flow: married + dependents
    # + others, qualifying-child-only parent-pointer claims, and under-15
    # no-parent fallback to the household's main filing unit.
    base_units, _, reference_unit_key = _build_base_tax_units(people)
    person_by_index = {person.index: person for person in people}
    main_unit_key = _choose_main_filing_unit(base_units, reference_unit_key)

    final_unit_key_by_person: dict[int, tuple] = {}
    roles_by_person: dict[int, str] = {}

    for unit_key, unit in base_units.items():
        final_unit_key_by_person[unit.head_index] = unit_key
        roles_by_person[unit.head_index] = HEAD
        if unit.spouse_index is not None:
            final_unit_key_by_person[unit.spouse_index] = unit_key
            roles_by_person[unit.spouse_index] = SPOUSE

    dependent_claims: dict[int, tuple] = {}
    for person in sorted(people, key=lambda item: (item.age, item.line_no)):
        if person.index in final_unit_key_by_person or person.married_spouse_present:
            continue

        age_eligible = qualifying_child_age_test(
            age=person.age,
            is_full_time_student=person.is_full_time_student,
            is_permanently_disabled=person.is_permanently_disabled,
        )
        if person.parent_lines and age_eligible:
            parent_units = [
                unit_key
                for unit_key, unit in base_units.items()
                if any(
                    parent_line in unit.claimant_lines
                    for parent_line in person.parent_lines
                )
            ]
            unit_key = _choose_best_parent_unit_by_total_money_income(
                parent_units,
                base_units,
            )
            if unit_key is not None:
                dependent_claims[person.index] = unit_key
                continue

        if not person.parent_lines and person.age < 15 and main_unit_key is not None:
            dependent_claims[person.index] = main_unit_key

    for person_index, unit_key in dependent_claims.items():
        final_unit_key_by_person[person_index] = unit_key
        roles_by_person[person_index] = DEPENDENT

    for person in people:
        if person.index in final_unit_key_by_person:
            continue
        unit_key = ("single", person.line_no)
        final_unit_key_by_person[person.index] = unit_key
        roles_by_person[person.index] = HEAD

    related_to_head_or_spouse: dict[int, bool] = {}
    unit_members: dict[tuple, list[_HouseholdPerson]] = {}
    head_spouse_lines_by_unit: dict[tuple, set[int]] = {}
    for person_index, unit_key in final_unit_key_by_person.items():
        unit_members.setdefault(unit_key, []).append(person_by_index[person_index])
        if roles_by_person[person_index] in {HEAD, SPOUSE}:
            head_spouse_lines_by_unit.setdefault(unit_key, set()).add(
                person_by_index[person_index].line_no
            )

    filing_status_by_unit: dict[tuple, str] = {}
    for unit_key, members in unit_members.items():
        roles = {person.index: roles_by_person[person.index] for person in members}
        has_spouse = any(role == SPOUSE for role in roles.values())
        has_dependents = any(role == DEPENDENT for role in roles.values())
        claimant_lines = head_spouse_lines_by_unit.get(unit_key, set())

        for person in members:
            if roles[person.index] in {HEAD, SPOUSE}:
                related_to_head_or_spouse[person.index] = True
                continue
            related_to_head_or_spouse[person.index] = any(
                parent_line in claimant_lines for parent_line in person.parent_lines
            ) or reference_related_to_head_or_spouse(person.relationship_code)

        if has_spouse:
            filing_status_by_unit[unit_key] = "JOINT"
        elif has_dependents:
            filing_status_by_unit[unit_key] = "HEAD_OF_HOUSEHOLD"
        else:
            filing_status_by_unit[unit_key] = "SINGLE"

    return (
        final_unit_key_by_person,
        roles_by_person,
        filing_status_by_unit,
        related_to_head_or_spouse,
    )


def construct_tax_units(
    person: pd.DataFrame,
    year: int,
    mode: str = POLICYENGINE_MODE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_columns = {
        "PH_SEQ",
        "A_LINENO",
        "A_AGE",
        "A_MARITL",
        "A_SPOUSE",
        "PEPAR1",
        "PEPAR2",
        "A_EXPRRP",
    }
    missing = sorted(
        column for column in required_columns if column not in person.columns
    )
    if missing:
        raise KeyError(
            "Missing required CPS columns for tax-unit construction: "
            + ", ".join(missing)
        )
    if mode not in SUPPORTED_TAX_UNIT_CONSTRUCTION_MODES:
        raise ValueError(
            "Unsupported tax-unit construction mode "
            f"{mode!r}. Expected one of: "
            + ", ".join(sorted(SUPPORTED_TAX_UNIT_CONSTRUCTION_MODES))
        )

    original_index = person.index
    person = _precompute_tax_unit_inputs(person.reset_index(drop=True), mode)
    person_assignments = pd.DataFrame(index=original_index)
    unit_key_records: list[tuple] = []
    unit_filing_records: list[str] = []

    household_unit_key_by_row: dict[Any, tuple] = {}
    household_role_by_row: dict[Any, str] = {}
    household_related_flag_by_row: dict[Any, bool] = {}

    assignment_fn = (
        _determine_final_assignments_for_household_policyengine
        if mode == POLICYENGINE_MODE
        else _determine_final_assignments_for_household_census_documented
    )

    for household_id, household in person.groupby("PH_SEQ", sort=False):
        household_people = _prepare_household_people(household, int(household_id))
        (
            unit_key_by_person,
            roles_by_person,
            filing_status_by_unit,
            related_to_head_or_spouse,
        ) = assignment_fn(household_people, year)

        for row_index in household.index:
            unit_key = (int(household_id),) + tuple(unit_key_by_person[row_index])
            household_unit_key_by_row[row_index] = unit_key
            household_role_by_row[row_index] = roles_by_person[row_index]
            household_related_flag_by_row[row_index] = related_to_head_or_spouse[
                row_index
            ]

        for unit_key, filing_status in filing_status_by_unit.items():
            unit_key_records.append((int(household_id),) + tuple(unit_key))
            unit_filing_records.append(filing_status)

    ordered_household_unit_keys = [
        household_unit_key_by_row[row_index] for row_index in person.index
    ]
    dense_unit_ids = {
        unit_key: unit_id
        for unit_id, unit_key in enumerate(
            dict.fromkeys(ordered_household_unit_keys),
            start=1,
        )
    }
    person_assignments["TAX_ID"] = np.array(
        [dense_unit_ids[unit_key] for unit_key in ordered_household_unit_keys],
        dtype=np.int64,
    )
    person_assignments["tax_unit_role_input"] = np.array(
        [household_role_by_row[row_index] for row_index in person.index]
    ).astype("S")
    person_assignments["is_related_to_head_or_spouse"] = np.array(
        [household_related_flag_by_row[row_index] for row_index in person.index],
        dtype=bool,
    )

    tax_unit = pd.DataFrame(
        {
            "TAX_ID": np.array(
                [dense_unit_ids[unit_key] for unit_key in unit_key_records],
                dtype=np.int64,
            ),
            "filing_status_input": np.array(unit_filing_records).astype("S"),
        }
    ).drop_duplicates("TAX_ID")
    tax_unit = tax_unit.sort_values("TAX_ID").reset_index(drop=True)

    return person_assignments, tax_unit
