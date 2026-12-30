"""Construct tax units from CPS-like household rows.

PolicyEngine builds a kinship graph before assignment. Among qualifying
children it ranks filing parents first, then estimated AGI, then head line.
Only remaining people can be qualifying relatives. Code 10 presumes an
(A)–(G) relative unless a path establishes otherwise. Section 152(d)(2)(H)
requires established kinship and never confers filing status. A qualifying
child can confer head-of-household status even outside (A)–(G).

The support proxy pools connected families' nonnegative money incomes,
splits spouses' income equally and allocates each shortfall proportionally.
A child's own contribution excludes SSI and public assistance. A direct
pointer to a filing parent skips the self-support test, and a reversed
code alone cannot make the reference person a dependent. A resident parent
identified by code or pointer rules out the under-15 presumption.

A couple stays joint if either spouse passes the qualifying-child relationship
and both age tests for a filing unit, regardless of support. A widowed head needs
a reported or imputed death in the prior two tax years to qualify as a
surviving spouse. Section 2(a) tests sons, daughters and
stepchildren separately, even when ordinary claims on them are barred.
Census mode has its own assignment logic and skips support calculations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context
from functools import partial
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from microunit.kinship import KinshipGraph
from microunit.rule_helpers import (
    REFERENCE_PERSON_CODES,
    dependent_gross_income_limit,
    qualifying_child_age_test,
    reference_relationship_allows_qualifying_child,
    reference_relationship_allows_qualifying_relative,
    substantial_gainful_activity_amount,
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
_EARNINGS_COLUMN = "_tax_unit_earnings"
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
    spouse_death_year: int | None
    spouse_line: int | None
    parent_lines: tuple[int, ...]
    gross_income_cents: int
    earnings_cents: int
    claimant_income: int | float  # PolicyEngine cents, Census dollars
    total_money_income: float
    family_support_income: int
    own_support_income: int
    is_full_time_student: bool
    reports_difficulty: bool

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
    claimant_income: int | float = 0
    total_money_income: float = 0.0
    head_age: int = 0


def _integer_id(value, column: str) -> int:
    """Parse integer strings and reject numeric IDs that int would truncate."""
    try:
        identifier = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{column} requires a whole number, got {value!r}") from exc
    if not isinstance(value, (str, bytes)) and identifier != value:
        raise ValueError(f"{column} requires a whole number, got {value!r}")
    return identifier


def _pointer_line(row: pd.Series, column: str, policyengine: bool) -> int | None:
    value = row.get(column, 0)
    if pd.isna(value) or (isinstance(value, str) and not value.strip()):
        return None
    value = _integer_id(value, column) if policyengine else int(value)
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

_CENT_CONTEXT = Context(prec=60, rounding=ROUND_HALF_EVEN, traps=[])


def _round_cents(values: np.ndarray) -> np.ndarray:
    """Round signed dollar amounts to cents, breaking decimal ties to even."""
    scaled = values * 100
    rounded = np.rint(scaled)
    cents = rounded.astype(np.int64)
    # Allow for both conversion to float and multiplication by 100.
    # Measure the spacing at the magnitude. At zero it can underflow.
    with np.errstate(under="ignore"):
        tolerance = 2 * np.spacing(np.abs(scaled))
    near_half = np.abs(scaled - rounded) >= 0.5 - tolerance
    for i in np.flatnonzero(near_half):
        amount = _CENT_CONTEXT.create_decimal(repr(float(values[i])))
        scaled_amount = _CENT_CONTEXT.multiply(amount, 100)
        cents[i] = int(_CENT_CONTEXT.to_integral_value(scaled_amount))
    return cents


def _positive_cents(person: pd.DataFrame, column: str) -> np.ndarray:
    if column not in person:
        return np.zeros(len(person), dtype=np.int64)
    return _round_cents(_positive_series(person, column))


def _gross_component(person: pd.DataFrame, column: str, *, cents: bool) -> np.ndarray:
    """Select interest for the whole table in cents or Census dollars."""
    positive = _positive_cents if cents else _positive_series
    if column != "INT_VAL":
        return positive(person, column)
    if "TRDINT_VAL" in person:
        outside = _numeric_array(person, "TRDINT_VAL", default=np.nan)
        if not np.isnan(outside).all():
            outside = np.fmax(outside, 0)
            return _round_cents(outside) if cents else outside
    total = positive(person, "INT_VAL")
    if "RINT_VAL1" in person and "RINT_VAL2" in person:
        total -= positive(person, "RINT_VAL1") + positive(person, "RINT_VAL2")
        return np.maximum(total, 0)
    return total


def _retirement_interest(person: pd.DataFrame, *, cents: bool) -> np.ndarray:
    """Restore only interest excluded from gross income for money totals."""
    positive = _positive_cents if cents else _positive_series
    total = positive(person, "INT_VAL")
    outside = _gross_component(person, "INT_VAL", cents=cents)
    return np.maximum(total - outside, 0)


def _gross_income_cents(person: pd.DataFrame) -> np.ndarray:
    cents = np.zeros(len(person), dtype=np.int64)
    for column in _GROSS_COMPONENTS:
        cents += _gross_component(person, column, cents=True)
    return cents


def estimate_dependent_gross_income(person: pd.DataFrame) -> np.ndarray:
    """Gross income proxy in dollars, rounding each component to cents first."""
    return _gross_income_cents(person) / 100


def _has_disability(person: pd.DataFrame) -> np.ndarray:
    has_disability = np.zeros(len(person), dtype=bool)
    for flag in DISABILITY_FLAGS:
        if flag in person:
            has_disability |= _numeric_array(person, flag) == 1
    return has_disability


def _is_full_time_student(person: pd.DataFrame, mode: str) -> np.ndarray:
    enrolled_values = _numeric_array(person, "A_ENRLW")
    full_time_values = _numeric_array(person, "A_FTPT")
    school_level_values = _numeric_array(person, "A_HSCOL")
    # Limit this to tax-unit construction: CPS TAX_ID behavior treats current
    # high-school or college enrollment as strong student evidence for young
    # adults even when the full-time flag is absent or part-time.
    students = ((enrolled_values == 1) & (full_time_values == 1)) | (
        (enrolled_values == 1) & np.isin(school_level_values, [1, 2])
    )
    column = "FULL_TIME_STUDENT_IN_TAX_YEAR"
    if mode != POLICYENGINE_MODE or column not in person:
        return students

    answers = person[column]
    if not isinstance(answers, pd.Series):
        raise ValueError(f"Duplicate column: {column}")
    error = f"{column} requires 0, 1 or a blank"
    for index, value in enumerate(answers):
        if not pd.api.types.is_scalar(value):
            raise ValueError(error)
        if pd.isna(value) or (isinstance(value, str) and not value.strip()):
            continue
        try:
            answer = _integer_id(value, column)
        except ValueError:
            raise ValueError(error) from None
        if answer not in (0, 1):
            raise ValueError(error)
        students[index] = bool(answer)
    return students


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
        gross = _gross_income_cents(person)
        agi = gross + _positive_cents(person, "SS_VAL")
        person[_GROSS_INCOME_COLUMN] = gross
        person[_EARNINGS_COLUMN] = (
            _positive_cents(person, "WSAL_VAL")
            + _positive_cents(person, "SEMP_VAL")
            + _positive_cents(person, "FRSE_VAL")
        )
        person[_CLAIMANT_INCOME_COLUMN] = agi
        benefits = _positive_cents(person, "SSI_VAL") + _positive_cents(
            person, "PAW_VAL"
        )
        cents = agi + benefits + _retirement_interest(person, cents=True)
        if "PTOTVAL" in person:
            total = _numeric_array(person, "PTOTVAL", default=np.nan)
            reported = ~np.isnan(total)
            cents[reported] = _round_cents(total[reported])
        # Half-cents preserve odd cents when a couple splits its income.
        # A child's own contribution always uses their unsplit income.
        pooled = 2 * np.maximum(cents, 0)
        own = np.maximum(pooled - 2 * benefits, 0)
        person[_SUPPORT_INCOME_COLUMN] = list(
            zip(pooled.tolist(), own.tolist(), strict=True)
        )
    else:
        # Census keeps its original dollar ranking and column-level fallback.
        gross_income = sum(
            _gross_component(person, name, cents=False) for name in _GROSS_COMPONENTS
        )
        person[_CLAIMANT_INCOME_COLUMN] = gross_income + _positive_series(
            person, "SS_VAL"
        )
        person[_TOTAL_MONEY_INCOME_COLUMN] = (
            _numeric_array(person, "PTOTVAL")
            if "PTOTVAL" in person
            else person[_CLAIMANT_INCOME_COLUMN].to_numpy(dtype=float, copy=False)
            + _retirement_interest(person, cents=False)
        )
    person[_HAS_DISABILITY_COLUMN] = _has_disability(person)
    person[_IS_FULL_TIME_STUDENT_COLUMN] = _is_full_time_student(person, mode)
    return person


def _prepare_household_people(
    household: pd.DataFrame,
    household_id: int,
    mode: str = POLICYENGINE_MODE,
) -> list[_HouseholdPerson]:
    if _CLAIMANT_INCOME_COLUMN not in household:
        household = _precompute_tax_unit_inputs(household.copy(), mode)
    policyengine = mode == POLICYENGINE_MODE
    people = []
    for index, row in household.iterrows():
        line_no = int(row["A_LINENO"])
        parent_lines = tuple(
            parent
            for parent in (
                _pointer_line(row, "PEPAR1", policyengine),
                _pointer_line(row, "PEPAR2", policyengine),
            )
            if parent is not None
        )
        relationship_code = row.get("A_EXPRRP")
        if pd.isna(relationship_code):
            relationship_code = None
        else:
            relationship_code = int(relationship_code)
        family_income = own_income = 0
        if policyengine:
            family_income, own_income = row[_SUPPORT_INCOME_COLUMN]
        people.append(
            _HouseholdPerson(
                index=index,
                household_id=household_id,
                line_no=line_no,
                age=int(row["A_AGE"]),
                relationship_code=relationship_code,
                marital_status=int(row.get("A_MARITL", 7)),
                # Reuse the pointer parser for a positive whole year here.
                spouse_death_year=_pointer_line(row, "SPOUSE_DEATH_YEAR", True)
                if policyengine
                else None,
                spouse_line=_pointer_line(row, "A_SPOUSE", policyengine),
                parent_lines=parent_lines,
                gross_income_cents=int(row[_GROSS_INCOME_COLUMN])
                if policyengine
                else 0,
                earnings_cents=int(row[_EARNINGS_COLUMN]) if policyengine else 0,
                claimant_income=int(row[_CLAIMANT_INCOME_COLUMN])
                if policyengine
                else float(row[_CLAIMANT_INCOME_COLUMN]),
                total_money_income=0.0
                if policyengine
                else float(row[_TOTAL_MONEY_INCOME_COLUMN]),
                family_support_income=family_income,
                own_support_income=own_income,
                is_full_time_student=bool(row[_IS_FULL_TIME_STUDENT_COLUMN]),
                reports_difficulty=bool(row[_HAS_DISABILITY_COLUMN]),
            )
        )
    return people


def _choose_pair_head(
    person_a: _HouseholdPerson,
    person_b: _HouseholdPerson,
    graph: KinshipGraph | None,
) -> tuple[_HouseholdPerson, _HouseholdPerson]:
    # Census still gives precedence to either reference code.
    for head, spouse in ((person_a, person_b), (person_b, person_a)):
        if graph is None:
            if head.relationship_code in REFERENCE_PERSON_CODES:
                return head, spouse
        elif head.line_no == graph.reference:
            return head, spouse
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
        head, spouse = _choose_pair_head(person_a, person_b, graph)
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
        if graph is None and (
            head.relationship_code in REFERENCE_PERSON_CODES
            or spouse.relationship_code in REFERENCE_PERSON_CODES
        ):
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
        if graph is None and person.relationship_code in REFERENCE_PERSON_CODES:
            reference_unit_key = unit.key

    if graph is not None and graph.reference is not None:
        reference_unit_key = base_unit_by_person[by_line[graph.reference].index]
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


@dataclass(frozen=True)
class _Claim:
    target: tuple
    claimant: tuple
    basis: str
    priority: int


def _search(
    component: set[tuple],
    incoming: dict[tuple, dict[tuple, int]],
    blockers: dict[tuple, set[tuple]],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ranks of winning and removed claims in one connected component.

    For fixed filers the only necessary removals are *all* filer-to-filer
    claims on unprotected targets. Removing a child claim would otherwise
    revive a weaker relative claim. Removing anything else cannot help cover
    a nonfiler. This lets us optimize over filers without enumerating removals.
    """
    best = None

    def visit(filers: set[tuple], dependents: set[tuple]) -> None:
        nonlocal best
        while True:
            possible = component - dependents
            must_file = set()
            must_depend = set()
            for target in component:
                sources = incoming[target].keys() & possible
                if not sources or blockers[target] & filers:
                    must_file.add(target)
                if target in dependents:
                    # A dependent couple can't have a filing protector.
                    must_depend.update(blockers[target])
                    if len(sources) == 1:
                        must_file.update(sources)
            if (filers | must_file) & (dependents | must_depend):
                return
            if must_file <= filers and must_depend <= dependents:
                break
            filers |= must_file
            dependents |= must_depend

        # Even a future protector cannot save these claims. With every
        # unit decided this lower bound is the exact set of removals.
        drops = [
            rank
            for target in filers
            if blockers[target].isdisjoint(possible)
            for source, rank in incoming[target].items()
            if source in filers
        ]
        if best is not None and len(drops) > -best[0]:
            return
        undecided = possible - filers
        if undecided:
            target = min(undecided, key=lambda t: (len(incoming[t]), t))
            visit(filers.copy(), dependents | {target})
            visit(filers | {target}, dependents.copy())
            return

        # Higher ranks are stronger. A qualifying child always outranks
        # every fallback, so taking max implements the dead-claim rule.
        winners = [
            max(rank for source, rank in incoming[t].items() if source in filers)
            for t in dependents
        ]
        score = (
            -len(drops),
            tuple(-rank for rank in sorted(drops)),
            tuple(sorted(winners, reverse=True)),
        )
        if best is None or score > best:
            best = score

    visit(set(), set())
    assert best is not None  # All filing is feasible after enough removals.
    return best[2], tuple(-rank for rank in best[1])


def _resolve_claims(
    choices: list[_Claim], keep_joint_if_filing: dict[tuple, set[tuple]]
) -> tuple[dict[tuple, _Claim], list[_Claim]]:
    """Resolve strongest-first claims, including conditional joint protection."""
    weakest_first = choices[::-1]
    incoming = {key: {} for key in keep_joint_if_filing}
    for rank, claim in enumerate(weakest_first):
        incoming[claim.target][claim.claimant] = rank

    # Both a claim and a joint-return veto can couple two filing decisions.
    # Independent components have additive removal counts. Merging sorted
    # lists preserves their first difference for both lexicographic ties.
    neighbors = {key: set() for key in incoming}
    for target, sources in incoming.items():
        for other in sources.keys() | keep_joint_if_filing[target]:
            neighbors[target].add(other)
            neighbors[other].add(target)
    remaining = set(incoming)
    winners = {}
    dropped = []
    while remaining:
        component = {remaining.pop()}
        pending = list(component)
        while pending:
            new = neighbors[pending.pop()] - component
            component.update(new)
            pending.extend(new)
        remaining -= component
        if len(component) == 1:
            continue
        selected, removed = _search(component, incoming, keep_joint_if_filing)
        for rank in selected:
            claim = weakest_first[rank]
            winners[claim.target] = claim
        dropped.extend(removed)
    return winners, [weakest_first[i] for i in sorted(dropped)]


def _surviving_spouse_draw(seed: int, household_id: int, line_no: int) -> float:
    """A repeatable number in [0, 1) for one person."""
    digest = hashlib.sha256(f"{seed}:{household_id}:{line_no}".encode("ascii"))
    return (int.from_bytes(digest.digest()[:8], "big") >> 11) / 2**53


class _DependencyRules:
    """Build one claim per eligible pair before selecting the filers."""

    def __init__(
        self,
        graph: KinshipGraph,
        units: dict[tuple, _BaseTaxUnit],
        year: int,
        *,
        surviving_spouse_share: float | None = None,
        surviving_spouse_seed: int | None = None,
    ) -> None:
        self.year = year
        self.surviving_spouse_share = surviving_spouse_share
        self.surviving_spouse_seed = surviving_spouse_seed
        self.graph = graph
        self.rows = graph.by_line
        self.units = units
        self.income, self.families = _family_support_inputs(graph, units)
        self.limit = round(dependent_gross_income_limit(year) * 100)
        self.earnings_limit_cents = round(
            substantial_gainful_activity_amount(year) * 12 * 100
        )
        self.dropped_claims: list[_Claim] = []

    def _supported(self, x: int, unit: _BaseTaxUnit) -> bool:
        return _provides_majority_support(
            self.income[x],
            sum(self.income[i] for i in unit.claimant_lines),
            *self.families[x],
        )

    def _passes_self_support(self, x: int) -> bool:
        total, size = self.families[x]
        return 2 * size * self.rows[x].own_support_income <= total

    def _is_permanently_disabled(self, p: _HouseholdPerson) -> bool:
        return p.reports_difficulty and p.earnings_cents <= self.earnings_limit_cents

    def _child_relationship_and_age(self, x: int, unit: _BaseTaxUnit) -> bool:
        """The same child must pass both tests, possibly through different filers."""
        p = self.rows[x]
        filers = unit.claimant_lines
        if not any(x in self.graph.qc[a] for a in filers):
            return False
        return self._is_permanently_disabled(p) or (
            qualifying_child_age_test(p.age, p.is_full_time_student, year=self.year)
            and any(p.age < self.rows[a].age for a in filers)
        )

    def _child_claim(self, target: tuple, x: int, unit: _BaseTaxUnit) -> _Claim | None:
        if not self._child_relationship_and_age(x, unit):
            return None
        p = self.rows[x]
        filers = unit.claimant_lines
        # A parent by pointer claims without the 152(c)(1)(D) self-support
        # test. Every other route applies it, a dependent parent's child included.
        if any((a, x) in self.graph.pointers for a in filers):
            return _Claim(target, unit.key, "pointer_qc", 3)
        if not self._passes_self_support(x):
            return None
        parent = any(self.graph.child(a, x) for a in filers)
        by_code = (
            self.graph.reference in filers
            and reference_relationship_allows_qualifying_child(p.relationship_code)
        )
        return _Claim(
            target, unit.key, "code_qc" if by_code else "graph_qc", 3 if parent else 2
        )

    def _relative_basis(
        self, members: tuple[int, ...], unit: _BaseTaxUnit
    ) -> str | None:
        # Either spouse can establish kinship. Both must pass the two financial
        # tests for the same unit. A known (H) path overrides an ambiguous code.
        bases = {
            self.graph.relative_basis(a, x)
            for a in unit.claimant_lines
            for x in members
        }
        if not any(bases) or not all(
            self.rows[x].gross_income_cents < self.limit and self._supported(x, unit)
            for x in members
        ):
            return None
        return next(b for b in ("graph_qr", "graph_qr_h", "code10_qr") if b in bases)

    def _under_15(self, x: int, unit: _BaseTaxUnit) -> bool:
        p = self.rows[x]
        ref = self.graph.reference
        if (
            p.age >= 15
            or ref not in unit.claimant_lines
            or not self.rows[ref].starts_base_unit
            or any(parent in self.rows for parent in self.graph.parents[x])
        ):
            return False
        if reference_relationship_allows_qualifying_relative(p.relationship_code):
            return p.gross_income_cents < self.limit and (
                not reference_relationship_allows_qualifying_child(p.relationship_code)
                or self._passes_self_support(x)
            )
        # Even a pointer to an absent person precludes this fallback.
        return not p.parent_lines and p.spouse_line is None

    def _rank(self, claim: _Claim) -> tuple:
        unit = self.units[claim.claimant]
        return (
            claim.priority,
            unit.claimant_income,
            -unit.claimant_lines[0],
            -self.units[claim.target].claimant_lines[0],
        )

    def settle(self) -> dict[tuple, _Claim]:
        choices = []
        keep_joint_if_filing = {key: set() for key in self.units}
        for key, target in self.units.items():
            members = target.claimant_lines
            x = members[0]
            for other, unit in self.units.items():
                if other == key:
                    continue
                if len(members) == 2 and any(
                    self._child_relationship_and_age(i, unit) for i in members
                ):
                    # Kinship and child age suffice, even without support.
                    keep_joint_if_filing[key].add(other)
                if not self.graph.can_claim(unit.claimant_lines, members):
                    continue
                if len(members) == 1 and (child := self._child_claim(key, x, unit)):
                    choices.append(child)
                elif basis := self._relative_basis(members, unit):
                    choices.append(_Claim(key, other, basis, 1))
                elif len(members) == 1 and self._under_15(x, unit):
                    choices.append(_Claim(key, other, "under_15", 0))

        choices.sort(key=self._rank, reverse=True)
        claims, self.dropped_claims = _resolve_claims(choices, keep_joint_if_filing)
        return claims

    def _inside_death_window(self, person: _HouseholdPerson) -> bool:
        if person.spouse_death_year is not None:
            return person.spouse_death_year in (self.year - 2, self.year - 1)
        if self.surviving_spouse_share is None:
            return False
        return (
            _surviving_spouse_draw(
                self.surviving_spouse_seed, person.household_id, person.line_no
            )
            < self.surviving_spouse_share
        )

    def surviving_spouse(self, unit: _BaseTaxUnit, claims: dict[tuple, _Claim]) -> bool:
        """IRC 2(a) disregards 152(b)(1), (b)(2) and (d)(1)(B)."""
        head = unit.claimant_lines[0]
        person = self.rows[head]
        if person.marital_status != 4 or not self._inside_death_window(person):
            return False
        filers = self.units.keys() - claims.keys()
        for key, other in self.units.items():
            if key == unit.key:
                continue
            # Section 152(c) keeps its own joint-return condition. A child
            # who files jointly can count only through majority support.
            files_jointly = key in filers and other.spouse_index is not None
            child_claimants = set() if files_jointly else filers - {key}
            for x in other.claimant_lines:
                if not self.graph.child(head, x):
                    continue
                # Rank each child even when the reference-person restriction
                # bars an ordinary claim.
                candidates = (
                    claim
                    for k in child_claimants
                    if (claim := self._child_claim(key, x, self.units[k]))
                )
                winner = max(candidates, key=self._rank, default=None)
                if winner is not None:
                    if winner.claimant == unit.key:
                        return True
                elif self._supported(x, unit):
                    return True
        return False


def _determine_final_assignments_for_household_policyengine(
    people: list[_HouseholdPerson],
    year: int,
    *,
    surviving_spouse_share: float | None = None,
    surviving_spouse_seed: int | None = None,
    basis_by_person: dict[int, str] | None = None,
) -> tuple[dict[int, tuple], dict[int, str], dict[tuple, str], dict[int, bool]]:
    """Optionally record assignment evidence by row index for diagnostics."""
    graph = KinshipGraph(people)
    units, by_person, _ = _build_base_tax_units(people, graph)
    rules = _DependencyRules(
        graph,
        units,
        year,
        surviving_spouse_share=surviving_spouse_share,
        surviving_spouse_seed=surviving_spouse_seed,
    )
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
            # A resident spouse rules out living apart under 7703(b).
            qualifies = head not in graph.spouses and any(
                graph.child(head, p.line_no) or (head, p.line_no) in graph.foster
                for p in members
            )
            status = "HEAD_OF_HOUSEHOLD" if qualifies else "SEPARATE"
        elif rules.surviving_spouse(unit, claims):
            status = "SURVIVING_SPOUSE"
        elif any(
            # All 152(c) claims count. Exclude only (H) claims and
            # unrelated minors placed by the under-15 presumption.
            related[p.index] and bases[p.index] != "graph_qr_h"
            for p in members
        ):
            status = "HEAD_OF_HOUSEHOLD"
        else:
            status = "SINGLE"
        statuses[key] = status
    return assignments, roles, statuses, related


def _determine_final_assignments_for_household_census_documented(
    people: list[_HouseholdPerson],
    year: int,
) -> tuple[dict[int, tuple], dict[int, str], dict[tuple, str], dict[int, bool]]:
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
            is_permanently_disabled=person.reports_difficulty,
            year=year,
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
    *,
    surviving_spouse_share: float | None = None,
    surviving_spouse_seed: int | None = None,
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

    if surviving_spouse_share is not None or surviving_spouse_seed is not None:
        if mode != POLICYENGINE_MODE:
            raise ValueError(
                "surviving_spouse_share and surviving_spouse_seed require policyengine mode"
            )
        if surviving_spouse_share is None or surviving_spouse_seed is None:
            raise ValueError(
                "Provide both surviving_spouse_share and surviving_spouse_seed"
            )
        if (
            isinstance(surviving_spouse_share, bool)
            or not isinstance(surviving_spouse_share, Real)
            or not 0 <= surviving_spouse_share <= 1
        ):
            raise ValueError("surviving_spouse_share must be a number from 0 to 1")
        if isinstance(surviving_spouse_seed, bool) or not isinstance(
            surviving_spouse_seed, (int, np.integer)
        ):
            raise ValueError("surviving_spouse_seed must be an integer")

    original_index = person.index
    person = _precompute_tax_unit_inputs(person.reset_index(drop=True), mode)
    if mode == POLICYENGINE_MODE:
        # Keep the graph's exact integer keys through grouping and sorting.
        for column in ("PH_SEQ", "A_LINENO"):
            person[column] = pd.Series(
                [_integer_id(value, column) for value in person[column]],
                dtype=object,
            )
    person_assignments = pd.DataFrame(index=original_index)
    unit_key_records: list[tuple] = []
    unit_filing_records: list[str] = []

    household_unit_key_by_row: dict[Any, tuple] = {}
    household_role_by_row: dict[Any, str] = {}
    household_related_flag_by_row: dict[Any, bool] = {}

    assignment_fn = (
        partial(
            _determine_final_assignments_for_household_policyengine,
            surviving_spouse_share=surviving_spouse_share,
            surviving_spouse_seed=surviving_spouse_seed,
        )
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
    # In PolicyEngine number units by household and the first member in
    # line order. Census retains encounter order, including across households.
    unit_order = ordered_household_unit_keys
    if mode == POLICYENGINE_MODE:
        unit_order = [
            household_unit_key_by_row[i]
            for i in person.sort_values(["PH_SEQ", "A_LINENO"]).index
        ]
    dense_unit_ids = {
        unit_key: unit_id
        for unit_id, unit_key in enumerate(
            dict.fromkeys(unit_order),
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
