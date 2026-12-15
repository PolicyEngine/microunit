# microunit

`microunit` is PolicyEngine's unit-assignment package for microdata.

It is part of the PolicyEngine microdata stack:

- `microimpute`: fill missing variables and transfer attributes across data
  sources.
- `microcalibrate`, eventually maybe `microweight`: align microdata to external
  targets.
- `microunit`: construct policy units from person and relationship records.
- `microplex`: synthesize, rebuild, and evaluate full microdata systems.

It separates "who belongs with whom" from benefit and tax formulas. The same
person table can have several policy units layered on top of it:

- SPM units for poverty measurement.
- Tax units for filing and dependency rules.
- SNAP units for food assistance eligibility.
- Medicaid MAGI households, which are usually focal-person units rather than a
  single partition of the household.

The package starts with the common primitives those systems need:

- `UnitPartition`: one unit ID per person, useful for SPM, tax, and many SNAP
  assignment outputs.
- `EgoUnitMembership`: one membership set per focal person, useful for MAGI-like
  rules where units can overlap.
- SPM simplification adapters for programs whose true unit rules are not yet
  implemented.
- Diagnostics for comparing partitions within households.
- Conservative adapters that preserve existing unit IDs from source data.

## Install

```bash
uv pip install -e ".[dev]"
```

## Example

```python
import pandas as pd
from microunit.units import assign_spm_partition

persons = pd.DataFrame(
    {
        "person_id": [1, 2, 3],
        "household_id": [10, 10, 10],
        "family_id": [100, 100, 101],
    }
)

partition = assign_spm_partition(persons)
print(partition.to_frame())
```

## Rules-based tax-unit construction

`microunit` includes the rules-based tax-unit / filing-status construction
engine extracted from
[`policyengine-us-data`](https://github.com/PolicyEngine/policyengine-us-data).
It applies federal filing and dependency rules to assign people into tax
units, infer each person's role (head / spouse / dependent), and infer a
filing status per unit. It is the same engine reused across the CPS and ACS
pipelines there, and is **source-agnostic**: it operates on
already-normalized, CPS-like person frames. It is consumed by
`policyengine-us-data` and `microplex-us`.

```python
import pandas as pd
from microunit import construct_tax_units

# person uses CPS-like column names (see "Input contract" below).
person_assignments, tax_unit = construct_tax_units(person, year=2024)
```

`construct_tax_units(person, year, mode="policyengine")` returns:

- **`person_assignments`** (indexed like the input): `TAX_ID` (`int64`,
  dense 1-based id), `tax_unit_role_input` (bytes: `HEAD` / `SPOUSE` /
  `DEPENDENT`), `is_related_to_head_or_spouse` (bool).
- **`tax_unit`** (one row per `TAX_ID`): `filing_status_input` (bytes:
  `JOINT` / `HEAD_OF_HOUSEHOLD` / `SURVIVING_SPOUSE` / `SEPARATE` /
  `SINGLE`).

The string columns are byte strings (the HDF5-friendly encoding used by the
source pipeline); decode with `.decode()`.

A `UnitPartition` adapter is also provided:

```python
from microunit.units import construct_tax_partition

partition = construct_tax_partition(person, year=2024)  # UnitPartition(unit_type="tax")
```

### Modes

The default **`"policyengine"`** mode (`microunit.POLICYENGINE_MODE`)
uses the dependency and support estimates below. **`"census_documented"`**
(`microunit.CENSUS_DOCUMENTED_MODE`) follows the published Census tax-model
flow. It skips the adult qualifying-relative test and the PolicyEngine
support calculations.

#### PolicyEngine dependency rules

People aged 18 or older and minors with `A_MARITL` codes 1–6 start
filing units. Spouses present together share a unit. The first pass checks
qualifying children by parent pointer, youngest first. A filing parent,
including a spouse on a joint return, takes precedence over a non-parent.
A non-parent can claim a qualifying child only if the child is younger
than at least one filer, unless the child is permanently disabled.

Only the unit that ultimately contains the reference person can claim by
relationship code. If conflicting evidence makes the reference person move
in a cycle, the model uses only pointer claims for the initial units.

Without a resident parent, a child, grandchild, sibling
or foster child (codes 5, 7, 9 and 11) can qualify as a child regardless of
gross income if they meet the age rules, have no spouse in their unit and
provide at most half their own support. **Only this no-parent branch tests
a qualifying child's self-support.**

A remaining filer can claim a relative identified by a parent pointer in
either direction or by an eligible reference code. Gross income must be
below the year's limit and that filer must provide **more than half** the
relative's support. For a married couple, either spouse can establish
kinship for both. Both must pass the income and support tests for the same
claimant. The couple stays joint if either spouse meets the qualifying-child
age test and has a parent pointer to someone in the household. The survey
does not establish whether they actually file jointly.

#### Children of dependent parents

Under IRC 152(b)(1), a dependent cannot claim anyone. The model resolves
parents first, including teen parents. A child stays with a filing parent
if possible. Otherwise, the model checks whether the child qualifies for
the unit claiming a dependent parent, directly or through that parent.
When several adults could claim the child, the model gives priority to
the dependent parent's claimant. If both parents are dependents, it tries
their claimants in `PEPAR1`, `PEPAR2` order. It does not compare the
claimants' incomes under IRC 152(c)(4)(A)(ii).

The parent can establish qualifying-child kinship under IRC 152(c)(2)
in three ways.

- The parent points to a filer, making the child that filer's grandchild.
- A filer points to the parent, making the child that filer's sibling.
- The reference person **files** in that unit and the parent's code is 5,
  7, 8, 9 or 11. These codes identify a grandchild, later descendant,
  sibling, niece or nephew, or child of a foster child, respectively.

This kinship counts for `is_related_to_head_or_spouse`. A child who meets
the age and younger-than-filer rules counts as a qualifying child for
head-of-household status without a self-support test. If either age rule
fails, the same kinship can establish a qualifying relative, subject to
the gross income limit and majority support test.

#### Remaining minors

If a minor cannot follow a dependent parent, try the final reference
unit's qualifying-child test by code first. A child under 15 can also
join that unit with a qualifying-relative code and gross income below
the limit, regardless of majority support. Otherwise the minor forms a
separate unit.

With no resident parent, try the reference unit's qualifying-child test
for codes 5, 7, 9 and 11, including self-support. For other codes, minors
under 15 join the reference unit if they have no parent pointers. With
only out-of-household pointers they need a qualifying-relative code and
gross income below the limit. Only minors without a resident parent use
the separate ages 15–17 fallback, which requires the full qualifying-relative
tests. Unclaimed minors form their own units.

#### Filing status

Separated heads need a dependent child, including a foster child, for
`HEAD_OF_HOUSEHOLD`. For `SURVIVING_SPOUSE` the model uses widowed status
(`A_MARITL=4`) because the death year is unavailable. It requires a
dependent son, daughter or stepchild of any age, including a qualifying
relative. A parent pointer to a filer or code 5 when the head is the
reference person establishes that relationship. A foster child (code 11)
or a grandchild relationship alone does not qualify.

#### PolicyEngine support estimate

Parent and spouse pointers connect families, as do codes 1–11 to the
reference person. The model floors money income at zero, splits spouses'
combined income equally and divides the pool into equal shares. Each member
pays toward their own share first. Others cover the shortfall in proportion
to their incomes. Comparisons use integer cents, retaining half-cents for
spouse splits.

Family income includes SSI and public assistance. Without `PTOTVAL`,
PolicyEngine adds positive `SSI_VAL` and `PAW_VAL` to the fallback income
(gross income plus positive Social Security). Census keeps the original
fallback. The no-parent child test excludes both benefits from the child's
own contribution. A claimant's own SSI and public assistance count toward
support the claimant provides to others. This applies Publication 501's
TANF treatment to both benefits as a modeling assumption. The publication
does not name SSI.

PolicyEngine omits unrelated adult household members under IRC 152(d)(2)(H)
because the CPS partner code also covers roommates. It does not model
multiple-support agreements under IRC 152(d)(3).

### Input contract

Required CPS columns (raises `KeyError` if missing): `PH_SEQ`, `A_LINENO`,
`A_AGE`, `A_MARITL`, `A_SPOUSE`, `PEPAR1`, `PEPAR2`, `A_EXPRRP`.

Optional evidence columns (used when present, safely defaulted otherwise):
income components (`WSAL_VAL`, `SEMP_VAL`, `FRSE_VAL`, `INT_VAL`, `DIV_VAL`,
`RNT_VAL`, `CAP_VAL`, `UC_VAL`, `OI_VAL`, `ANN_VAL`, `PNSN_VAL`, `SS_VAL`,
`SSI_VAL`, `PAW_VAL`),
total money income (`PTOTVAL`), enrollment (`A_ENRLW`, `A_FTPT`, `A_HSCOL`),
and disability flags (`PEDISDRS`, `PEDISEAR`, `PEDISEYE`, `PEDISOUT`,
`PEDISPHY`, `PEDISREM`). Relationship codes follow the CPS ASEC `A_EXPRRP`
recode, exposed as `microunit.CPSRelationshipCode`. PolicyEngine raises
`ValueError` for duplicate `PTOTVAL`, `SSI_VAL` or `PAW_VAL` columns.

### ACS column mapping is the consumer's responsibility

The ACS PUMS -> CPS column mapping (`acs_to_cps_columns.py` in
`policyengine-us-data`) is **not** part of `microunit`. That ~500-line module
is ACS-PUMS-specific (`RELSHIPP`/`RELP` translation, marital-status recoding,
and heuristic spouse/parent-pointer inference, since ACS provides no universal
spouse or parent pointers) and belongs with the ACS reader. Consumers reading
ACS should map their PUMS columns onto the CPS-like contract above and then
call `construct_tax_units`. Accordingly, the ACS-specific tests from
`policyengine-us-data` remain there; the full CPS construction test suite is
ported here.

### Packaged data

The qualifying-relative gross income limit (the personal/dependent exemption
amount under IRC 151(d), used by the IRC 152(d)(1)(B) gross income test) ships
as package data at `microunit/data/dependent_gross_income_limit.yaml` and is
loaded via `importlib.resources`, so the engine does not depend on
`policyengine-us` being installed.

## Scope

This package should construct unit assignments and explain them. It should not
calculate benefits, taxes, or eligibility amounts. Policy engines remain
responsible for program formulas.

Near-term roadmap:

1. Move reusable SPM unit assignment out of `spm-calculator`.
2. Move reusable tax-unit construction out of `policyengine-us-data` /
   `policyengine-us`. (Done -- see "Rules-based tax-unit construction" above.)
3. Add CPS and ACS source adapters for Microplex.
4. Use SPM units as the temporary simplification for SNAP, Medicaid/MAGI, and
   other program units.
5. Replace those simplifications with real program rules once Microplex has a
   stable end-to-end unit pipeline.
