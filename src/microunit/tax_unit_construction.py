"""Construct tax units from CPS-like household rows.

PolicyEngine builds a kinship graph before assignment. Among qualifying
children it ranks filing parents first, then estimated AGI, then head line.
Only remaining people can be qualifying relatives. Code 10 presumes an
(A)–(G) relative unless a path establishes otherwise. Section 152(d)(2)(H)
requires established kinship and never confers filing status.

The support proxy pools connected families' nonnegative money incomes,
splits spouses' income equally and allocates each shortfall proportionally.
A child's own contribution excludes SSI and public assistance. A direct
pointer to a filing parent skips the self-support test, and a reversed
code alone cannot make the reference person a dependent.

A child-age spouse related as a qualifying child to a filer keeps the
couple joint. Widowed status proxies for the death-year window. Section
2(a) tests sons, daughters and stepchildren separately from ordinary claims.
Census mode has its own assignment logic and skips support calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microunit.kinship import KinshipGraph
from microunit.rule_helpers import (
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
    gross_income_cents: int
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


_GROSS_COMPONENTS = (
    "WSAL_VAL",
    "SEMP_VAL",
    "FRSE_VAL",
    "INT_VAL",
    "DIV_VAL",
    "RNT_VAL",
    "CAP_VAL",
    "UC_VAL",
    "OI_VAL",
    "ANN_VAL",
    "PNSN_VAL",
)


def _gross_income_cents(person: pd.DataFrame) -> np.ndarray:
    cents = np.zeros(len(person), dtype=np.int64)
    for column in _GROSS_COMPONENTS:
        if column in person:
            cents += np.rint(_positive_series(person, column) * 100).astype(np.int64)
    return cents


def estimate_dependent_gross_income(person: pd.DataFrame) -> np.ndarray:
    """Gross income proxy in dollars, rounding each component to cents first."""
    return _gross_income_cents(person) / 100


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
        cents = _gross_income_cents(person)
        gross_income = cents / 100
        person[_GROSS_INCOME_COLUMN] = cents
    else:
        # Keep Census income ranking independent of PolicyEngine's rounding.
        gross_income = sum(_positive_series(person, name) for name in _GROSS_COMPONENTS)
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
    mode: str = POLICYENGINE_MODE,
) -> list[_HouseholdPerson]:
    gross_cents = None
    if mode == POLICYENGINE_MODE:
        gross_cents = (
            household[_GROSS_INCOME_COLUMN].to_numpy(copy=False)
            if _GROSS_INCOME_COLUMN in household
            else _gross_income_cents(household)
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
        family_income = own_income = 0
        if mode == POLICYENGINE_MODE:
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
                gross_income_cents=int(gross_cents[row_number])
                if gross_cents is not None
                else 0,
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
    graph: KinshipGraph | None = None,
) -> tuple[dict[tuple, _BaseTaxUnit], dict[int, tuple], tuple | None]:
    by_line = {person.line_no: person for person in people}
    paired_indices: set[int] = set()
    units: dict[tuple, _BaseTaxUnit] = {}
    base_unit_by_person: dict[int, tuple] = {}
    reference_unit_key: tuple | None = None

    married_pairs: set[tuple[int, int]] = set()
    for person in people:
        if graph is not None:
            other = graph.spouses.get(person.line_no)
            if (
                other is not None
                and person.marital_status in {1, 2}
                and by_line[other].marital_status in {1, 2}
            ):
                married_pairs.add(tuple(sorted((person.line_no, other))))
            continue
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
        # In PolicyEngine even an unclaimed teen can be a filing parent.
        if person.index in paired_indices or (
            graph is None and not person.starts_base_unit
        ):
            continue
        unit = _single_tax_unit(person)
        units[unit.key] = unit
        base_unit_by_person[person.index] = unit.key
        if person.relationship_code in {code.value for code in REFERENCE_PERSON_CODES}:
            reference_unit_key = unit.key

    return units, base_unit_by_person, reference_unit_key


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
    graph: KinshipGraph,
    base_units: dict[tuple, _BaseTaxUnit],
) -> tuple[dict[int, int], dict[int, tuple[int, int]]]:
    """Pool real household members, splitting spouses' income in half-cents."""
    income = {i: p.family_support_income for i, p in graph.by_line.items()}
    for unit in base_units.values():
        if unit.spouse_index is not None:
            head, spouse = unit.claimant_lines
            income[head] = income[spouse] = (income[head] + income[spouse]) // 2

    families = {}
    for line in income:
        if line not in families:
            family = graph.family(line)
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


@dataclass(frozen=True)
class _Claim:
    target: tuple
    claimant: tuple
    basis: str
    priority: int

    @property
    def qualifying_child(self) -> bool:
        return self.basis in {"pointer_qc", "graph_qc", "code_qc"}


class _DependencyRules:
    """Build alternatives once. Each pass uses only the current filers."""

    def __init__(
        self, graph: KinshipGraph, units: dict[tuple, _BaseTaxUnit], year: int
    ) -> None:
        self.graph = graph
        self.rows = graph.by_line
        self.units = units
        self.income, self.families = _family_support_inputs(graph, units)
        self.limit = round(dependent_gross_income_limit(year) * 100)
        self.dropped_claims: list[_Claim] = []

    def _supported(self, x: int, unit: _BaseTaxUnit) -> bool:
        return _provides_majority_support(
            self.income[x],
            sum(self.income[i] for i in unit.claimant_lines),
            *self.families[x],
        )

    def _child_basis(self, x: int, unit: _BaseTaxUnit) -> str | None:
        p = self.rows[x]
        filers = unit.claimant_lines
        if not _child_age_test(p) or not any(
            x in self.graph.qc[a] and self.graph.can_claim(a, x) for a in filers
        ):
            return None
        if not p.is_permanently_disabled and all(
            p.age >= self.rows[a].age for a in filers
        ):
            return None
        # A parent by pointer claims without the 152(c)(1)(D) self-support
        # test. Every other route applies it, a dependent parent's child included.
        if any((a, x) in self.graph.pointers for a in filers):
            return "pointer_qc"
        total, size = self.families[x]
        if 2 * size * p.own_support_income > total:
            return None
        if (
            self.graph.reference in filers
            and reference_relationship_allows_qualifying_child(p.relationship_code)
        ):
            return "code_qc"
        return "graph_qc"

    def _relative_basis(
        self, members: tuple[int, ...], unit: _BaseTaxUnit
    ) -> str | None:
        # Either spouse can establish kinship. Both must pass the two financial
        # tests for the same unit. A known (H) path overrides an ambiguous code.
        bases = {
            self.graph.relative_basis(a, x)
            for a in unit.claimant_lines
            for x in members
            if self.graph.can_claim(a, x)
        }
        if not any(bases) or not all(
            self.rows[x].gross_income_cents < self.limit and self._supported(x, unit)
            for x in members
        ):
            return None
        return next(b for b in ("graph_qr", "graph_qr_h", "code10_qr") if b in bases)

    def _under_15(self, x: int, unit: _BaseTaxUnit) -> bool:
        p = self.rows[x]
        if (
            p.age >= 15
            or self.graph.reference not in unit.claimant_lines
            or any((a, x) in self.graph.pointers for a in p.parent_lines)
            or reference_relationship_allows_qualifying_child(p.relationship_code)
        ):
            return False
        if reference_relationship_allows_qualifying_relative(p.relationship_code):
            return p.gross_income_cents < self.limit
        # A minor with no relative code and no pointers still joins a filing
        # reference person's unit. That confers no filing status.
        return not p.parent_lines

    def settle(self) -> dict[tuple, _Claim]:
        """Re-rank all claims until the assignments and eligible filers agree."""
        choices = []
        keep_joint_if_filing = {}
        for key, target in self.units.items():
            members = target.claimant_lines
            x = members[0]
            keep_joint_if_filing[key] = set()
            for other, unit in self.units.items():
                if other == key:
                    continue
                if len(members) == 2:
                    # CPS doesn't establish whether a couple files a substantive
                    # joint return. A child-age spouse with kin among the filers
                    # keeps the entire pair joint, regardless of income.
                    if any(
                        _child_age_test(self.rows[i])
                        and i in self.graph.qc[a]
                        and self.graph.can_claim(a, i)
                        for i in members
                        for a in unit.claimant_lines
                    ):
                        keep_joint_if_filing[key].add(other)
                        continue
                elif basis := self._child_basis(x, unit):
                    parent = basis == "pointer_qc" or (
                        basis == "code_qc"
                        and self.rows[x].relationship_code
                        == CPSRelationshipCode.OWN_CHILD
                    )
                    choices.append(_Claim(key, other, basis, 3 if parent else 2))
                    continue
                # Store reserve alternatives. No relative claim can win while
                # any filing unit has a qualifying-child claim on this person.
                if basis := self._relative_basis(members, unit):
                    choices.append(_Claim(key, other, basis, 1))
                elif len(members) == 1 and self._under_15(x, unit):
                    choices.append(_Claim(key, other, "under_15", 0))

        def rank(claim: _Claim):
            unit = self.units[claim.claimant]
            # 152(c)(4). claimant_income stands in for AGI: positive gross
            # components plus positive Social Security, pooled across filers,
            # with no deduction for losses. Break ties by head line.
            # The target's line only makes the search independent of row order.
            return (
                claim.priority,
                unit.claimant_income,
                -unit.claimant_lines[0],
                -self.units[claim.target].claimant_lines[0],
            )

        choices.sort(key=rank, reverse=True)
        while True:
            claims, unsettled = self._search(choices, keep_joint_if_filing)
            if not unsettled:
                return claims
            # 152(b)(1) can leave no stable answer: a claim makes its target a
            # dependent, which frees the person who then claims its claimant.
            # Nobody has to claim a dependent, so give up the weakest claim
            # whose absence settles the household.
            for claim in reversed(unsettled):
                others = [c for c in choices if c != claim]
                claims, still_unsettled = self._search(others, keep_joint_if_filing)
                if not still_unsettled:
                    self.dropped_claims.append(claim)
                    return claims
            self.dropped_claims.append(unsettled[-1])
            choices.remove(unsettled[-1])

    def _search(
        self, choices: list[_Claim], keep_joint_if_filing: dict[tuple, set[tuple]]
    ) -> tuple[dict[tuple, _Claim], list[_Claim]]:
        """Return settled claims, or the ranked claims that come and go forever."""
        seen: list[dict[tuple, _Claim]] = [{}]
        # Each pass depends only on the last, and the household has finitely
        # many assignments, so the passes either settle or repeat a cycle.
        while True:
            filers = self.units.keys() - seen[-1].keys()
            updated = {}
            for claim in choices:
                if (
                    claim.target in updated
                    or claim.claimant not in filers
                    or keep_joint_if_filing[claim.target] & filers
                ):
                    continue
                updated[claim.target] = claim
                filers.discard(claim.target)
            # Claims by a new dependent disappear on the next pass. A former
            # dependent with no remaining claimant can then file in their own right.
            if updated in seen:
                cycle = seen[seen.index(updated) :]
                return updated, [
                    c
                    for c in choices
                    if any(s.get(c.target) == c for s in cycle)
                    and any(s.get(c.target) != c for s in cycle)
                ]
            seen.append(updated)

    def surviving_spouse(self, unit: _BaseTaxUnit, claims: dict[tuple, _Claim]) -> bool:
        """IRC 2(a) disregards 152(b)(1), (b)(2) and (d)(1)(B)."""
        head = unit.claimant_lines[0]
        if self.rows[head].marital_status != 4:
            return False
        for key, other in self.units.items():
            if key == unit.key:
                continue
            for x in other.claimant_lines:
                if not self.graph.child(head, x) or not self.graph.can_claim(head, x):
                    continue
                # Test this child individually, even if married or filing.
                # The qualifying-relative route still needs majority support
                # and cannot displace another taxpayer's qualifying child.
                claim = claims.get(key)
                if claim and claim.qualifying_child and claim.claimant != unit.key:
                    continue
                if self._child_basis(x, unit) or self._supported(x, unit):
                    return True
        return False


def _determine_final_assignments_for_household_policyengine(
    people: list[_HouseholdPerson],
    year: int,
    *,
    basis_by_person: dict[int, str] | None = None,
) -> tuple[dict[int, tuple], dict[int, str], dict[tuple, str], dict[int, bool]]:
    """Optionally record assignment evidence by row index for diagnostics."""
    graph = KinshipGraph(people)
    units, by_person, _ = _build_base_tax_units(people, graph)
    rules = _DependencyRules(graph, units, year)
    claims = rules.settle()
    bases = basis_by_person if basis_by_person is not None else {}
    assignments = {}
    roles = {}
    related = {}
    dependents = {key: [] for key in units if key not in claims}
    for p in people:
        key = by_person[p.index]
        claim = claims.get(key)
        if claim:
            key = claim.claimant
            dependents[key].append(p)
            roles[p.index] = DEPENDENT
        else:
            roles[p.index] = SPOUSE if p.index == units[key].spouse_index else HEAD
        assignments[p.index] = key
        bases[p.index] = claim.basis if claim else "filer"
        related[p.index] = bases[
            p.index
        ] != "under_15" or reference_relationship_allows_qualifying_relative(
            p.relationship_code
        )

    statuses = {}
    for key, members in dependents.items():
        unit = units[key]
        head = unit.claimant_lines[0]
        if unit.spouse_index is not None:
            status = "JOINT"
        elif graph.by_line[head].marital_status == 6:
            # 7703(b) requires the separated head's own dependent child.
            has_child = any(
                graph.child(head, p.line_no) or (head, p.line_no) in graph.foster
                for p in members
            )
            status = "HEAD_OF_HOUSEHOLD" if has_child else "SEPARATE"
        elif rules.surviving_spouse(unit, claims):
            status = "SURVIVING_SPOUSE"
        elif any(related[p.index] and bases[p.index] != "graph_qr_h" for p in members):
            status = "HEAD_OF_HOUSEHOLD"
        else:
            status = "SINGLE"
        statuses[key] = status
    return assignments, roles, statuses, related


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
        household_people = _prepare_household_people(household, int(household_id), mode)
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
