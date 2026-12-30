# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- towncrier release notes start -->

## [0.2.0] - 2026-12-30

### Added

- PolicyEngine mode accepts `FULL_TIME_STUDENT_IN_TAX_YEAR` for the qualifying child age test. Missing answers keep the existing enrollment test.


## [0.1.7] - 2026-12-27

### Changed

- Generate the dated dependency limits from policyengine-us, look up the age limits by tax year, and use the published 2027 income limit for a qualifying relative ($5,500 instead of $5,300).


## [0.1.6] - 2026-12-25

### Fixed

- The dependent income test and the choice of claimant no longer count interest credited inside retirement accounts. They use `TRDINT_VAL`, or `INT_VAL` less `RINT_VAL1` and `RINT_VAL2`, when the table has those columns.


## [0.1.5] - 2026-12-25

### Fixed

- Widowed heads now file as head of household or single unless their spouse died in the two prior tax years and a child qualifies under section 2(a). The new `SPOUSE_DEATH_YEAR` column gives the year, or callers impute it with `surviving_spouse_share` and `surviving_spouse_seed`.


## [0.1.4] - 2026-12-24

### Fixed

- A reported difficulty now waives the qualifying-child age test only when yearly earnings are at or below twelve times Social Security's monthly substantial gainful activity amount.


## [0.1.3] - 2026-12-23

### Fixed

- In the default `"policyengine"` mode, filers can now claim adult relatives who meet the relationship, gross income and majority support tests of IRC 152(d). The model reads relationships from one kinship graph per household, built from parent and spouse pointers and the codes to the reference person.

  A filing parent has priority for a qualifying child. Among filing parents, or among other qualifying claimants if no parent qualifies, the highest estimated adjusted gross income wins. The model chooses a stable set of filers, giving up the fewest claims needed when none is stable. A child, grandchild, sibling or foster child of the reference person can qualify up to the statutory ages whatever their gross income, if they provide at most half their own support. A filing parent identified by a pointer can claim a qualifying child without that support test.

  All code-9 siblings share one virtual parent with the reference person. Stepsibling paths require four distinct people and never return to the parent they turn at, so a parent cannot be a qualifying child through a stepsibling. Spouses filing separately can qualify under (H) through independent shared ancestry. A resident parent identified by code 5 rules out the under-15 presumption. A couple stays joint when either spouse meets the qualifying-child relationship and both age tests for a filing unit, regardless of self-support.

  A separated head with a spouse link files as `SEPARATE`. Without that link, a separated head needs a dependent child, stepchild or foster child of their own to file as head of household. For other heads, any qualifying child can confer that status, even outside (A)–(G). A widowed head can count a son, daughter or stepchild under section 2(a) even when the child files separately or the restriction on claiming the reference person applies. If the child files `JOINT`, the joint-return condition in 152(c) still applies, so the widowed head must supply more than half the child's support. The `"census_documented"` assignments don't change.


## [0.1.2] - 2026-11-16

### Changed

- Test Python 3.15 while requiring Python 3.11 or later.


## [0.1.1] - 2026-10-12

### Changed

- Publish to PyPI with trusted publishing (OIDC) instead of a stored API token.


## [0.1.0] - 2026-05-30

### Added

- Initial release. Rules-based tax-unit construction engine (`construct_tax_units`, `policyengine` and `census_documented` modes) extracted from policyengine-us-data, conservative SPM/SNAP/Medicaid-MAGI unit adapters, partition primitives (`UnitPartition`, `EgoUnitMembership`), and partition-match diagnostics.
