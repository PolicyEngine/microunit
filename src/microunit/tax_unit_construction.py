"""Construct tax units from household relationships and income.

PolicyEngine considers qualifying children first, then qualifying relatives,
including adults. It estimates support by pooling family money income and
dividing support equally. It omits unrelated adult household members and
multiple-support agreements. The Census mode follows its own documented flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Any

import numpy as np
import pandas as pd

from microunit.rule_helpers import (
    REFERENCE_OWN_OR_FOSTER_CHILD_CODES,
    REFERENCE_PERSON_CODES,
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
_OWN_SUPPORT_INCOME_COLUMN = "_tax_unit_own_support_income"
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
    own_support_income: float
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


@dataclass(frozen=True)
class _ClaimCandidate:
    unit_key: tuple
    priority: int
    score: tuple[Any, ...]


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


def _own_support_income(
    person: pd.DataFrame, total_money_income: np.ndarray
) -> np.ndarray:
    if "PTOTVAL" not in person:
        # The fallback total already excludes SSI and public assistance.
        return total_money_income
    return np.maximum(
        total_money_income
        - _positive_series(person, "SSI_VAL")
        - _positive_series(person, "PAW_VAL"),
        0,
    )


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


def _precompute_tax_unit_inputs(person: pd.DataFrame) -> pd.DataFrame:
    gross_income = estimate_dependent_gross_income(person)
    person[_GROSS_INCOME_COLUMN] = gross_income
    person[_CLAIMANT_INCOME_COLUMN] = gross_income + _positive_series(person, "SS_VAL")
    total_money_income = (
        _numeric_array(person, "PTOTVAL")
        if "PTOTVAL" in person
        else person[_CLAIMANT_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
    )
    person[_TOTAL_MONEY_INCOME_COLUMN] = total_money_income
    person[_OWN_SUPPORT_INCOME_COLUMN] = _own_support_income(person, total_money_income)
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
    own_support_income = (
        household[_OWN_SUPPORT_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
        if _OWN_SUPPORT_INCOME_COLUMN in household
        else _own_support_income(household, total_money_income)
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
                own_support_income=float(own_support_income[row_number]),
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


def _choose_best_candidate(candidates: list[_ClaimCandidate]) -> tuple | None:
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda candidate: (candidate.priority, candidate.score),
    ).unit_key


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
    person_income: float,
    unit_income: float,
    family_income: float,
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
) -> tuple[dict[int, float], dict[int, tuple[float, int]]]:
    """Return each line's own income and its connected family's income and size."""
    reference = next(
        (p.line_no for p in people if p.relationship_code in REFERENCE_PERSON_CODES),
        None,
    )
    income = {p.line_no: max(p.total_money_income, 0.0) for p in people}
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
            income[head] = income[spouse] = (income[head] + income[spouse]) / 2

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
        totals = (fsum(income[i] for i in family), len(family))
        for member in family:
            families[member] = totals
    return income, families


def _qualifying_relative_claims(
    people: list[_HouseholdPerson],
    units: dict[tuple, _BaseTaxUnit],
    reference_unit_key: tuple | None,
    year: int,
) -> dict[tuple, tuple]:
    """Claim whole surviving units under the IRC 152(d) survey approximation.

    Either spouse can establish the relationship. We omit unrelated adult
    household members under 152(d)(2)(H) because the partner code also covers
    roommates. We do not model multiple-support agreements under 152(d)(3).
    """
    if len(units) < 2:
        return {}
    by_line = {p.line_no: p for p in people}
    income, families = _family_support_inputs(people, units)
    parents = {
        key: {parent for i in unit.claimant_lines for parent in by_line[i].parent_lines}
        for key, unit in units.items()
    }
    limit = dependent_gross_income_limit(year)

    def _claimant_for(key: tuple) -> tuple | None:
        lines = units[key].claimant_lines
        if any(by_line[i].gross_income >= limit for i in lines):
            return None
        reference_relative = any(
            reference_relationship_allows_qualifying_relative(
                by_line[i].relationship_code
            )
            for i in lines
        )
        candidates = []
        for other, unit in units.items():
            if other == key:
                continue
            is_child = not parents[key].isdisjoint(unit.claimant_lines)
            is_parent = not parents[other].isdisjoint(lines)
            if is_child or is_parent:
                priority = 60
            elif other == reference_unit_key and reference_relative:
                priority = 50
            else:
                continue
            unit_income = sum(income[i] for i in unit.claimant_lines)
            if all(
                _provides_majority_support(income[i], unit_income, *families[i])
                for i in lines
            ):
                candidates.append(
                    _ClaimCandidate(other, priority, _unit_income_score(other, units))
                )
        return _choose_best_candidate(candidates)

    # Settle the reference pointer first so its relatives see the same
    # surviving claimant in any iteration order. Only one unit per family
    # can pay a majority, so that claimant cannot itself be claimed here.
    claims = {}
    if reference_unit_key is not None:
        claimant = _claimant_for(reference_unit_key)
        if claimant is not None:
            claims[reference_unit_key] = claimant
            reference_unit_key = claimant
    for key in units:
        if key == reference_unit_key or key in claims:
            continue
        claimant = _claimant_for(key)
        if claimant is not None:
            claims[key] = claimant
    return claims


def _determine_final_assignments_for_household_policyengine(
    people: list[_HouseholdPerson],
    year: int,
) -> tuple[dict[int, tuple], dict[int, str], dict[tuple, str], dict[int, bool]]:
    base_units, base_unit_by_person, reference_unit_key = _build_base_tax_units(people)
    person_by_index = {person.index: person for person in people}
    person_by_line = {person.line_no: person for person in people}

    claims: dict[tuple, tuple] = {}
    survivors = dict(base_units)

    def _filing_parent_unit(person: _HouseholdPerson) -> tuple | None:
        # Under IRC 152(c)(4), filing parents take priority over anyone
        # who claims a dependent parent. Either spouse can be the parent.
        if not person.parent_lines:
            return None
        candidates = (
            key
            for key, unit in survivors.items()
            if unit.head_index != person.index
            and any(line in person.parent_lines for line in unit.claimant_lines)
        )
        return max(
            candidates, key=lambda k: _unit_income_score(k, survivors), default=None
        )

    # Retain the youngest-first qualifying-child pass. A dependent student
    # cannot subsequently claim a relative, even if they earn the most.
    for person in sorted(people, key=lambda item: (item.age, item.line_no)):
        key = base_unit_by_person.get(person.index)
        if key is None or base_units[key].spouse_index is not None:
            continue
        if not qualifying_child_age_test(
            age=person.age,
            is_full_time_student=person.is_full_time_student,
            is_permanently_disabled=person.is_permanently_disabled,
        ):
            continue
        parent = _filing_parent_unit(person)
        if parent is not None:
            claims[key] = parent
            del survivors[key]

    def _resolve_surviving_unit(key: tuple) -> tuple:
        while key in claims:
            # The parent chosen for a qualifying child may later become a
            # dependent. Check the other parent before following that chain.
            if claims[key] in claims:
                child = person_by_index[base_units[key].head_index]
                parent = _filing_parent_unit(child)
                if parent is not None:
                    return parent
            key = claims[key]
        return key

    reference = (
        _resolve_surviving_unit(reference_unit_key)
        if reference_unit_key is not None
        else None
    )

    support_inputs = None

    def _qualifies_without_resident_parent(person: _HouseholdPerson) -> bool:
        nonlocal support_inputs
        if any(line in person_by_line for line in person.parent_lines):
            return False
        if not qualifying_child_age_test(
            age=person.age,
            is_full_time_student=person.is_full_time_student,
            is_permanently_disabled=person.is_permanently_disabled,
        ):
            return False
        if support_inputs is None:
            support_inputs = _family_support_inputs(people, base_units)
        _, families = support_inputs
        total, size = families[person.line_no]
        # IRC 152(c)(1)(D) allows a child to provide up to half their support.
        # IRS Pub. 501 (2025), "Support Test (To Be a Qualifying Relative)",
        # generally attributes welfare to the state and Social Security used
        # for the child's own support to the child. TANF spent on another
        # person counts as support from the taxpayer who spends it. Pub. 501
        # does not name SSI. We infer that this needs-based benefit is state
        # support too. Both SSI and public assistance stay in the family total.
        return 2 * size * person.own_support_income <= total

    reference_children = []
    if reference is not None:
        for key, unit in list(survivors.items()):
            if key == reference or unit.spouse_index is not None:
                continue
            head = person_by_index[unit.head_index]
            if reference_relationship_allows_qualifying_child(
                head.relationship_code
            ) and _qualifies_without_resident_parent(head):
                claims[key] = reference
                reference_children.append(key)
                del survivors[key]

    relative_claims = _qualifying_relative_claims(people, survivors, reference, year)
    claims.update(relative_claims)
    for key in relative_claims:
        del survivors[key]
    if reference_unit_key is not None:
        reference_unit_key = _resolve_surviving_unit(reference_unit_key)
        # A newly dependent parent can redirect the reference person to
        # their other filing parent. Keep the children with that final unit.
        if reference_unit_key != reference:
            for key in reference_children:
                claims[key] = reference_unit_key

    final_unit_key_by_person: dict[int, tuple] = {}
    roles_by_person: dict[int, str] = {}
    for index, key in base_unit_by_person.items():
        final_unit_key_by_person[index] = _resolve_surviving_unit(key)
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
        claimant = _filing_parent_unit(person)
        if claimant is None:
            inherited = (
                final_unit_key_by_person[p.index]
                for p in parents
                if roles_by_person[p.index] == DEPENDENT
            )
            claimant = max(
                inherited, key=lambda k: _unit_income_score(k, survivors), default=None
            )
        if claimant is None and reference_unit_key is not None:
            if reference_relationship_allows_qualifying_child(person.relationship_code):
                if _qualifies_without_resident_parent(person):
                    claimant = reference_unit_key
            elif (not person.parent_lines and person.age < 15) or (
                (not parents or person.age < 15)
                and reference_relationship_allows_qualifying_relative(
                    person.relationship_code
                )
                and person.gross_income < dependent_gross_income_limit(year)
            ):
                claimant = reference_unit_key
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

        for person in members:
            if roles[person.index] in {HEAD, SPOUSE}:
                related_to_head_or_spouse[person.index] = True
                continue
            related_to_head_or_spouse[person.index] = (
                person.line_no in claimant_parents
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
                any(
                    parent_line in claimant_lines for parent_line in person.parent_lines
                )
                or reference_relationship_allows_qualifying_child(
                    person.relationship_code
                )
            )
            and qualifying_child_age_test(
                age=person.age,
                is_full_time_student=person.is_full_time_student,
                is_permanently_disabled=person.is_permanently_disabled,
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

        if head.marital_status == 4 and has_qualifying_child:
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
    person = _precompute_tax_unit_inputs(person.reset_index(drop=True))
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
