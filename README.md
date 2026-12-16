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

The model builds one kinship graph per household before assigning anyone.
`PEPAR1` and `PEPAR2` identify parents, including step and adoptive parents.
Mutual `A_SPOUSE` pointers identify spouses. The graph ignores self-links and
missing lines and drops every parent edge on a cycle together. The private
`dropped_cycles` set records the removed edges.

Each `A_EXPRRP` code describes a relationship **to the reference person**.
Codes 3 and 4 can supply an unambiguous spouse link if the pointers agree
or are missing. Codes 5 and 8 identify a child and a parent respectively.
For code 7 the graph inserts an unknown intervening child unless the pointers
already establish the grandchild path. For code 9 it inserts a shared parent.
These virtual people supply paths only. They receive no income shares and
cannot file. Code 11 links a foster child and that child's descendants to the
reference person, and to none of that person's relatives.
Codes 12–14 supply no link.

For a qualifying child, IRC 152(c)(2) includes descendants, siblings,
stepsiblings and their descendants. For a qualifying relative, the model
uses the relationships in 152(d)(2)(A)–(G), including ancestors, stepparents,
a sibling's children, a parent's siblings and the specified in-laws.
A filer can qualify through a spouse's children. On a joint return the
relationship to either filer counts.

- The model presumes code 10 (other relative) satisfies (A)–(G) when the
  reference person files and the graph supplies no more specific relationship.
  It cannot establish a qualifying child or extend kinship to a third person.
- 152(d)(2)(H) covers any member of the taxpayer's household. The model
  narrows it to an established relationship outside (A)–(G), because the
  partner code also covers roommates. The people must share an ancestor, or
  one person's spouse must share an ancestor with the other person. This
  includes first cousins and takes precedence over code 10. It leaves out
  people who share only a descendant, such as co-parents. An (H) dependent
  never qualifies a filer for head of household or surviving spouse.

#### Choosing a claimant

A qualifying child must be under 19, or a student under 24, and younger
than at least one filer. Assumed permanent disability waives both age tests.
The child can provide at most half their own support, except that a filing
parent identified by pointer claims without that support test. A qualifying
child has no gross income limit.

Under IRC 152(c)(4) a filing parent identified by pointer or code 5 has
priority. Among parents filing separately, or among nonparents if no parent
qualifies, the highest estimated adjusted gross income (AGI) wins. The
lowest head line breaks an exact tie. The model considers relative claims
only after all qualifying-child candidates, as required by 152(d)(1)(D).
Gross income must be strictly below the year's limit and the unit must
supply **more than half** the relative's support.

Spouses present together start a joint unit. The survey cannot establish
whether they file a substantive joint return. The model keeps them joint
if either has a qualifying-child relationship to a filer and passes the
child age test. Otherwise the pair can be claimed together if either spouse
establishes kinship and both pass the relative income and support tests
for the same unit.

The search resolves parent claims first and repeats until assignments stop
changing. When a filer becomes a dependent, their claims are reconsidered
among remaining filers under 152(b)(1). In some households no set of claims
is stable. For example, a grandparent can claim a disabled parent. The parent's
working child then files and claims the grandparent, which frees the parent to
file and claim that child, which frees the grandparent again. The model gives
up the weakest claim whose absence settles the household and records it in the
private `dropped_claims` list.
A dependent reference person's codes still describe
that person. Only a graph path can connect their claimant to another relative.
An unclaimed person heads a unit even if they would have no filing obligation.
This lets an independent teen parent claim a child.

Minors aged 15–17 without a resident parent need the full qualifying-child
or qualifying-relative tests. When the reference person files, a minor under
15 with no resident parent, a relative code and gross income below the limit
can join that unit without the majority support test. A child with code 5, 7,
9 or 11 who fails the qualifying-child support test cannot.
A child under 15 with no pointers and no relative code also joins the filing
reference person's unit. The model marks that child unrelated, and they
cannot confer head-of-household status.

#### Filing status

The model records each claim's basis internally. A qualifying child or a
dependent in (A)–(G), including presumed code 10 relatives, can qualify an
unmarried filer for `HEAD_OF_HOUSEHOLD`. A separated head needs a dependent
child of their own, including a foster child, under 7703(b).

For `SURVIVING_SPOUSE`, the model assumes a widowed head (`A_MARITL=4`)
is within the two tax years after the spouse's death because the actual
year is unknown. It separately tests a resident son, daughter or stepchild
under 2(a), disregarding the dependent-taxpayer, joint-return and gross
income bars in 152(b)(1), (b)(2) and (d)(1)(B). The child can file separately
from the head. A grandchild or foster placement alone cannot qualify.
A foster relationship to the reference person leaves another head's own
parent pointer intact.

#### PolicyEngine support estimate

The model pools money income for each connected family, including code 10.
It floors each person's `PTOTVAL` at zero and splits married filers' combined
income equally. With total family income Y and n people, each person's
estimated support is S = Y / n. A person with income y contributes toward
their own share first. A unit with income U supplies
`max(S - y, 0) × U / (Y - y)` when others have income. Comparisons use
integer cents and preserve half-cents on spouse splits.

Without `PTOTVAL`, family income uses the AGI proxy plus positive `SSI_VAL`
and `PAW_VAL`. For qualifying-child self-support the model excludes SSI
and public assistance from the child's own contribution. Those benefits
remain in the pool and count toward support their recipients provide to
others. Treating SSI like public assistance is an assumption. Census mode
uses its original income fallback and skips these support calculations.

#### Assumptions and limits

- Household membership stands in for residence. Income pooling estimates
  support without observing spending or multiple-support agreements under
  152(d)(3). The model does not test who paid to maintain the home, including
  for separated heads. It can assign several heads of household in one home
  and can assign that status to a head with no income.
- Any reported disability flag stands in for permanent and total disability
  under 22(e)(3). Current enrollment with a full-time flag or high-school
  or college evidence stands in for the five-month full-time student rule.
  Code 11 assumes an eligible placement without checking placement records.
- Gross income sums positive wage, self-employment, farm, interest, dividend,
  rental, capital gain, unemployment, other, annuity and pension amounts,
  rounding each component to cents before addition. The AGI proxy adds
  positive Social Security and combines both filers on a joint return.
  Losses, deductions and actual taxable amounts can change that ranking.
- A parent by pointer can claim a child who provides most of their own
  support. The model never claims the reference person on relationship codes
  alone. It needs a path of parent pointers and spouse links between them.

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
