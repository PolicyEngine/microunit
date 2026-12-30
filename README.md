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

`construct_tax_units(person, year, mode="policyengine", *, surviving_spouse_share=None, surviving_spouse_seed=None)` returns:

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
Mutual `A_SPOUSE` pointers identify spouses. The graph ignores self-links
and missing lines.

Each `A_EXPRRP` code describes a relationship **to the reference person**.
Codes 3 and 4 can supply an unambiguous spouse link if the pointers agree or
are missing. Codes 5 and 8 identify a child and a parent respectively.
The reference person and every code-9 person in the household share one
virtual parent.
The graph combines these edges with the pointers, then drops all parent
edges on cycles together and records them in the private `dropped_cycles`
set. For code 7 it then inserts an unknown
intervening child, unless the remaining edges already establish the
grandchild path or the insertion would close a cycle. These virtual people
supply paths. They receive no income shares and cannot file. A household
that lists more than one reference person gets no edges from codes. Code 11
links a foster child and that child's descendants to the reference person,
and to none of that person's relatives. Codes 12–14 supply no link.

For a qualifying child, IRC 152(c)(2) includes descendants, siblings,
stepsiblings and their descendants.
A stepsibling relationship requires four distinct people on the child–parent–spouse–child path.
A path through a stepsibling to their descendants never returns to that parent.
For a qualifying relative, the model uses the relationships in
152(d)(2)(A)–(G), including ancestors, stepparents, a sibling's children,
a parent's siblings and the specified in-laws.
A filer can qualify through a spouse's children. On a joint return the
relationship to either filer counts.

- The model presumes code 10 (other relative) satisfies (A)–(G) when the
  reference person files and the graph doesn't show how the two are related.
  The graph shows it when a path goes up any number of parents and then down
  any number of children, with a spouse link allowed at the start, at the top
  and at the end. That relationship then decides, even when it falls outside
  (A)–(G). Code 10 alone cannot establish a qualifying child or extend
  kinship to a third person.
- The codes describe people to the reference person. No unit can claim the
  reference person, or a couple that includes them, unless a path of parent
  pointers and spouse links connects one of the claimants to the reference
  person.
- 152(d)(2)(H) covers any member of the taxpayer's household. The model
  narrows it to an established relationship outside (A)–(G), because the
  partner code also covers roommates. The people must share an ancestor, or
  one person's spouse must share an ancestor with the other person. This
  includes first cousins and takes precedence over code 10. Spouses filing
  separately must share an ancestor independently of their spouse link to
  qualify through (H). This test leaves out people who share only a
  descendant, such as co-parents. An (H) dependent
  never qualifies a filer for head of household or surviving spouse.

#### Choosing a claimant

A qualifying child must be under 19, or a student under 24, and younger
than at least one filer. The model waives both age tests for assumed
permanent disability only when the person reports a difficulty and has low
yearly earnings.
The child can provide at most half their own support, except that a filing
parent identified by pointer claims without that support test. A qualifying
child has no gross income limit.

Supply `FULL_TIME_STUDENT_IN_TAX_YEAR` when you know whether the person
was a full-time student during part of each of at least five calendar
months of the tax year (IRC 152(c)(3) and (f)(2)). In PolicyEngine mode
the answer overrides current enrollment only for the age test. With no
answer, the survey test counts even part-time high school and college
students. Census mode ignores the column and always uses the survey test.

Under IRC 152(c)(4) a filing parent has priority, whether a pointer or code
5 or 8 identifies them, and a stepparent counts. Among parents filing
separately, or among nonparents if no parent qualifies, the highest
estimated adjusted gross income (AGI) wins. The lowest head line breaks an
exact tie. The model considers relative claims only after all
qualifying-child candidates, as required by 152(d)(1)(D). Gross income must
be strictly below the year's limit and the unit must supply **more than
half** the relative's support.

Spouses linked in the graph start a joint unit only when both have
`A_MARITL` 1 or 2. The survey cannot establish whether they file a
substantive joint return. The model keeps them joint
if either spouse has a qualifying-child relationship to a filing unit and
passes both child age tests for that unit, regardless of self-support.
Otherwise the pair can be claimed together if either spouse establishes
kinship and both pass the relative income and support tests for the same
unit.

A dependent can't claim anyone under 152(b)(1), so the model looks for a stable
set of filers. A set is stable when no filer in it can be claimed by another
filer, and a filer claims everyone else. If several sets are stable, the model
compares their claims from strongest to weakest and keeps the set that has the
stronger claim at the first difference. Parents' qualifying-child claims come
first, then nonparents', then relatives', then the under-15 presumption below.
Within each group, claims rank by AGI and then by head line.

In some households no set is stable. For example, a grandparent can claim a
disabled parent. The parent's working child then files and claims the
grandparent, which frees the parent to file and claim that child, which
frees the grandparent again. The model then gives up as few claims as it
can, trying the weakest first, and records them in the private
`dropped_claims` list. A dependent reference person's codes still describe
that person. Only a graph path can connect their claimant to another
relative. An unclaimed person heads a unit even if they would have no filing
obligation. This lets an independent teen parent claim a child.

Minors aged 15–17 without a resident parent need the full qualifying-child
or qualifying-relative tests. When a reference person who is at least 18 or
has ever married files, a minor under 15 with no resident parent, a relative
code and gross income below the limit can join that unit without the
majority support test. A parent established by code 5 counts as a resident
parent. A child with code 5, 7, 9 or 11 who fails the qualifying-child
support test cannot use this presumption. A child under 15 with no pointers and
no relative code also joins that unit. The model marks that child unrelated,
and they cannot confer head-of-household status.

#### Filing status

The model records each claim's basis internally. An unclaimed couple files `JOINT`.
A separated head (`A_MARITL=6`) with a spouse link in the graph files as
`SEPARATE` because a resident spouse rules out living apart under 7703(b).
Without a spouse link, a separated head files as `HEAD_OF_HOUSEHOLD` if they
claim a child, stepchild or foster child of their own. Otherwise they file
as `SEPARATE`.

By default, a widowed head (`A_MARITL=4`) files as `HEAD_OF_HOUSEHOLD`
if a qualifying child or another dependent confers that status, and as
`SINGLE` otherwise. For `SURVIVING_SPOUSE`, the spouse must have died in
one of the two tax years before `year` (2022 or 2023 for a 2024 return).
Supply the calendar year in `SPOUSE_DEATH_YEAR` on the head's row.
Any other known year leaves the default in place. For the year of the death,
the law treats the survivor as married all year and allows a joint return.
The model has no tax unit for a deceased spouse and cannot model that return.
It gives the default status instead, which usually overstates the tax.

Give the year with four digits: the model reads any positive number as a known
year, so a yes-or-no flag would rule the status out. A missing column, blank,
zero or negative value means the year is unknown.
In PolicyEngine mode, callers can supply both `surviving_spouse_share`
(a probability from 0 to 1) and `surviving_spouse_seed` (a Python or NumPy
integer) to impute whether an unknown year falls inside the window.
The draw repeats for the same seed, household ID and line number. A known
year always takes precedence. The package supplies no share. Measure it among
widowed heads who have a child qualifying under section 2(a), because a share
of all widowed people, most of them older, would be far too low. Callers should
record the source of any share they use. Census mode ignores the column
and rejects both options.

The American Community Survey item `MARHW` asks about widowhood in the past
12 months. Interviews run throughout the year, so a yes can refer to a death
in the survey year or the previous year. The item alone cannot establish
`SPOUSE_DEATH_YEAR`, and the package does not convert it.

Even inside the window, a widowed head needs a resident son, daughter or
stepchild who qualifies under section 2(a). The test disregards only
the dependent-taxpayer, joint-return and gross income bars in
152(b)(1), (b)(2) and (d)(1)(B). The child can file separately
from the head. The restriction on claiming the reference person does not
apply to this test. If the child passes the qualifying-child tests for any
filing unit, only the unit that 152(c)(4) ranks first can count the child.
Otherwise the head must supply more than half the child's support. A child
whose own unit files `JOINT` can count only through this support test because
152(c) retains its own joint-return condition.
A grandchild or foster placement alone cannot qualify.
A foster relationship to the reference person leaves another head's own
parent pointer intact.

For all remaining heads, any dependent claimed as a qualifying child under
152(c) confers `HEAD_OF_HOUSEHOLD` status under 2(b)(1)(A), even a sibling's
grandchild outside (A)–(G). Dependents in (A)–(G), including presumed code 10
relatives and foster children, also count. A minor assigned by the under-15
presumption counts only with a relative code (5, 7, 8, 9, 10 or 11). An (H)
dependent never counts. Other heads file as `SINGLE`.

#### PolicyEngine support estimate

The model pools money income for each connected family, including code 10.
It floors each person's `PTOTVAL` at zero and splits married filers' combined
income equally. With total family income Y and n people, each person's
estimated support is S = Y / n. A person with income y contributes toward
their own share first. A unit with income U supplies
`max(S - y, 0) × U / (Y - y)` when others have income. Comparisons use
integer cents and preserve half-cents on spouse splits.

For a person with no `PTOTVAL`, whether the column or the value is missing,
family income uses the AGI proxy plus positive `SSI_VAL` and `PAW_VAL`. For
qualifying-child self-support the model excludes SSI and public assistance
from the child's own contribution, and counts a married child's own income
without the spouse's half. Those benefits remain in the pool and count
toward support their recipients provide to others. Treating SSI like public
assistance is an assumption. Census mode uses its original income fallback
and skips these support calculations.

#### Assumptions and limits

- Household membership stands in for residence. Income pooling estimates
  support without observing spending or multiple-support agreements under
  152(d)(3). The model does not test who paid to maintain the home, including
  for separated heads. It can assign several heads of household in one home
  and can assign that status to a head with no income.
- The model assumes permanent and total disability under [22(e)(3)](https://www.law.cornell.edu/uscode/text/26/22)
  when someone reports at least one of the six difficulties and earns at most
  twelve times SSA's monthly substantial gainful activity amount ($18,600
  for the year in 2024). It adds wages (`WSAL_VAL`), self-employment
  (`SEMP_VAL`) and farm self-employment (`FRSE_VAL`), flooring each at zero
  so losses cannot offset other earnings. Missing values and missing columns
  count as zero. With no earnings data, the reported difficulty alone still
  determines the result. Low earnings do not prove disability, so the model
  still counts too many people. Annual totals can hide months above the limit.
  From 2020 on, a full year of work at $7.25 an hour also stays under the limit,
  although the IRS treats such work as substantial. The model misses people who
  became disabled partway through the year after earning more than the limit.
  The model uses the same limit for everyone because `PEDISEYE` combines
  blindness and serious difficulty seeing. It cannot establish legal blindness,
  and the tax definition has no separate blind limit. The model therefore
  misses legally blind people earning above this limit but within SSA's
  higher limit for blind people.
- The survey test uses current enrollment with a full-time flag or
  high-school or college evidence.
  Code 11 assumes an eligible placement without checking placement records.
- Gross income sums positive wage, self-employment, farm, interest, dividend,
  rental, capital gain, unemployment, other, annuity and pension amounts.
  Under 26 U.S.C. §§ 408(e)(1) and 501(a), interest credited inside a
  retirement account isn't gross income in the year it's credited.
  The dependent income test and the income that ranks claimants leave it
  out. In Census mode total money income decides first, so there it matters
  only for ties.
  Total money income (`PTOTVAL`) still counts it, including when estimated.
  Both modes use interest outside retirement accounts (`TRDINT_VAL`) for
  the whole table if the column contains any number, including zero.
  Blank or negative entries then count as zero.
  The regular survey files before 2019 have no `TRDINT_VAL`. Don't put them
  in one call with later files, or their interest counts as zero.
  If the column is absent or has no readable number, the model uses
  total interest (`INT_VAL`) and subtracts
  `RINT_VAL1` and `RINT_VAL2` only when both columns are present, flooring
  the result at zero. Older extracts without a complete breakdown can
  therefore overstate income. Census mode keeps dollar precision.
  The AGI proxy adds positive Social Security and combines both filers on a joint
  return. PolicyEngine mode rounds each component to cents before adding
  or subtracting amounts. It rounds
  using the shortest decimal that reads back as the same float (`repr`),
  with ties to even. Reported total income
  (`PTOTVAL`), SSI and public assistance use the same rounding rule.
  Losses, deductions and actual taxable amounts can change that ranking.
- A parent by pointer can claim a child who provides most of their own
  support. A minor under 15 can join an adult reference person's unit without
  evidence of support.

### Input contract

Required CPS columns (raises `KeyError` if missing): `PH_SEQ`, `A_LINENO`,
`A_AGE`, `A_MARITL`, `A_SPOUSE`, `PEPAR1`, `PEPAR2`, `A_EXPRRP`.

PolicyEngine assigns unit IDs (`TAX_ID`) by household ID (`PH_SEQ`) and
then by the lowest line number (`A_LINENO`) in each unit. Household IDs,
line numbers and parent and spouse pointers keep their exact integer values,
even when supplied as strings or unsigned integers. Renumbering lines
without changing their numeric order preserves unit IDs.

Optional evidence columns (used when present, safely defaulted otherwise):
spouse death year (`SPOUSE_DEATH_YEAR`), income components
(`WSAL_VAL`, `SEMP_VAL`, `FRSE_VAL`, `TRDINT_VAL`, `INT_VAL`,
`RINT_VAL1`, `RINT_VAL2`, `DIV_VAL`,
`RNT_VAL`, `CAP_VAL`, `UC_VAL`, `OI_VAL`, `ANN_VAL`, `PNSN_VAL`, `SS_VAL`,
`SSI_VAL`, `PAW_VAL`), total money income (`PTOTVAL`), enrollment
(`A_ENRLW`, `A_FTPT`, `A_HSCOL`), tax-year study
(`FULL_TIME_STUDENT_IN_TAX_YEAR`: 1 or True for yes, 0 or False for no,
blank for unknown), and disability flags (`PEDISDRS`,
`PEDISEAR`, `PEDISEYE`, `PEDISOUT`, `PEDISPHY`, `PEDISREM`). Relationship
codes follow the CPS ASEC `A_EXPRRP` recode, exposed as
`microunit.CPSRelationshipCode`. PolicyEngine raises `ValueError` for
an invalid or duplicate tax-year study answer column, duplicate
`PTOTVAL`, `SSI_VAL` or `PAW_VAL` columns, and for a household ID,
line number, pointer or `SPOUSE_DEATH_YEAR` that isn't a whole number.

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

`microunit/data/substantial_gainful_activity.yaml` contains SSA's
[monthly amounts for substantial gainful activity](https://www.ssa.gov/oact/cola/sga.html)
for people who are not blind from 2013 through 2027. The model uses the
latest amount effective in or before the requested year and multiplies it
by twelve. Years before 2013 raise `ValueError` in the default mode.

Both construction modes pass the tax year to `qualifying_child_age_test`.
Its defaults come from `microunit/data/dependent_age_limits.yaml`. Direct
calls without a year use the latest cutoffs. Explicit limits take priority.
For years before the first finite cutoff, the helper uses that first cutoff
to preserve its earlier behavior, including for students before 1989.

#### Refreshing the packaged parameters

Use Python 3.13 and the optional development extra to reproduce the snapshots.

```bash
uv pip install -e ".[dev,parameters]"
python tools/generate_parameters.py --output-dir build/parameters
diff -ru src/microunit/data build/parameters
```

Review differences before running `python tools/generate_parameters.py` to
refresh the package. `pytest tests/test_generated_parameters.py` compares the
amounts and their dates with the installed model, whichever version that is.
On the version that a file names as its source, it compares the whole file.
The test skips if the model isn't installed. The `Parameters` job of every
pull request installs the newest release and fails when an amount differs.

The generator reads published dates from the model's parameter YAML under
`gov.irs.dependent.ineligible_age`, `gov.irs.income.exemption.amount` and
`gov.ssa.sga.non_blind`. It does not run the model's projections.
Microunit carries the last packaged value forward. One amount doesn't come
from the model: its SSA series ends in 2026 at $1,690, so the generator adds
SSA's $1,770 for 2027 until the model has its own entry.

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
