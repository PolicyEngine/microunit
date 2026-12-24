"""Synthetic households for the section 2(a) death-year window."""

import numpy as np
import pandas as pd
import pytest
from test_kinship_cases import HOH, SINGLE, SURVIVING, _person

from microunit import construct_tax_units
from microunit.tax_unit_construction import _surviving_spouse_draw


def _base(marital=4):
    return pd.DataFrame(
        [
            _person(1, 45, 1, 60_000, marital=marital),
            _person(2, 10, 5, parents=[1]),
        ]
    ).drop(columns="SPOUSE_DEATH_YEAR")


def _check(people, heads, statuses, year=2024, **kwargs):
    assignments, units = construct_tax_units(people, year, **kwargs)
    head_lines = people.A_LINENO[assignments.tax_unit_role_input == b"HEAD"]
    by_unit = dict(
        zip(assignments.TAX_ID.loc[head_lines.index], head_lines, strict=True)
    )
    assert assignments.TAX_ID.map(by_unit).tolist() == heads
    assert {
        by_unit[u.TAX_ID]: u.filing_status_input.decode() for u in units.itertuples()
    } == statuses


def test_absent_column():
    _check(_base(), [1, 1], {1: HOH})


@pytest.mark.parametrize(
    "year,death,status",
    [
        (2024, None, HOH),
        (2024, "", HOH),
        (2024, 0, HOH),
        (2024, -1, HOH),
        (2024, 2023, SURVIVING),
        (2024, "2023", SURVIVING),
        (2024, 2022, SURVIVING),
        (2024, 2021, HOH),
        (2024, 2024, HOH),
        (2024, 2025, HOH),
        (2025, 2023, SURVIVING),
        (2025, 2022, HOH),
    ],
)
def test_window(year, death, status):
    _check(_base().assign(SPOUSE_DEATH_YEAR=[death, 0]), [1, 1], {1: status}, year)


def test_fractional_year():
    with pytest.raises(ValueError, match="SPOUSE_DEATH_YEAR"):
        construct_tax_units(_base().assign(SPOUSE_DEATH_YEAR=[2023.5, 0]), 2024)


@pytest.mark.parametrize(
    "death,grandchild,status",
    [(0, False, SINGLE), (2023, False, SURVIVING), (0, True, HOH)],
)
def test_adult_son(death, grandchild, status):
    rows = [
        _person(1, 60, 1, 60_000, marital=4, SPOUSE_DEATH_YEAR=death),
        _person(2, 26, 5, 6_000, [1]),
    ]
    if grandchild:
        rows.append(_person(3, 10, 7))
    _check(
        pd.DataFrame(rows), [1, 2, 1] if grandchild else [1, 2], {1: status, 2: SINGLE}
    )


@pytest.mark.parametrize("death,share", [(2023, None), (0, 1)])
@pytest.mark.parametrize("divorced", [True, False])
def test_requires_widow_and_child(death, share, divorced):
    people = (
        _base(5)
        if divorced
        else pd.DataFrame(
            [_person(1, 60, 1, 60_000, marital=4), _person(2, 18, 7, 6_000)]
        )
    )
    options = (
        {}
        if share is None
        else dict(surviving_spouse_share=share, surviving_spouse_seed=7)
    )
    _check(people.assign(SPOUSE_DEATH_YEAR=[death, 0]), [1, 1], {1: HOH}, **options)


@pytest.mark.parametrize("death,share,status", [(2015, 1, HOH), (2023, 0, SURVIVING)])
def test_known_year_wins(death, share, status, monkeypatch):
    def unexpected_draw(*args):
        pytest.fail("Known years must skip the draw")

    monkeypatch.setattr(
        "microunit.tax_unit_construction._surviving_spouse_draw", unexpected_draw
    )
    _check(
        _base().assign(SPOUSE_DEATH_YEAR=[death, 0]),
        [1, 1],
        {1: status},
        surviving_spouse_share=share,
        surviving_spouse_seed=7,
    )


@pytest.mark.parametrize(
    "seed,expected",
    [
        (7, [0.1137, 0.1439, 0.6357, 0.0830, 0.4089, 0.6092]),
        (3, [0.2424, 0.0896, 0.3657, 0.5462, 0.0019, 0.6061]),
    ],
)
def test_draw(seed, expected):
    assert [
        round(_surviving_spouse_draw(seed, i, 1), 4) for i in range(1, 7)
    ] == expected


def test_line_number_and_strict_threshold():
    draw = _surviving_spouse_draw(7, 1, 1)
    options = dict(surviving_spouse_share=draw, surviving_spouse_seed=7)
    _check(_base(), [1, 1], {1: HOH}, **options)
    _check(
        _base().assign(A_LINENO=[9, 2], PEPAR1=[-1, 9]),
        [9, 9],
        {9: SURVIVING},
        **options,
    )


@pytest.mark.parametrize(
    "share,seed,selected",
    [
        (0.25, 7, {1, 2, 4}),
        (0.25, 3, {1, 2, 5}),
        (0, 7, set()),
        (1, 7, set(range(1, 7))),
    ],
)
def test_stable_selection(share, seed, selected):
    people = pd.concat(
        [_base().assign(PH_SEQ=i) for i in range(1, 7)], ignore_index=True
    )
    for frame in (
        people,
        people.sample(frac=1, random_state=8),
        people[people.PH_SEQ.isin([2, 5])],
    ):
        assignments, units = construct_tax_units(
            frame,
            2024,
            surviving_spouse_share=share,
            surviving_spouse_seed=np.int64(seed),
        )
        statuses = units.set_index("TAX_ID").filing_status_input.str.decode("ascii")
        assert assignments.TAX_ID.map(statuses).tolist() == [
            SURVIVING if i in selected else HOH for i in frame.PH_SEQ
        ]


@pytest.mark.parametrize(
    "share,seed,message",
    [
        (0.25, None, "both"),
        (None, 7, "both"),
        (-0.1, 7, "share"),
        (1.1, 7, "share"),
        (float("nan"), 7, "share"),
        (1, 1.5, "seed"),
        (True, 7, "share"),
        (0.25, True, "seed"),
        ("0.25", 7, "share"),
        (0.25, "7", "seed"),
        (np.bool_(True), 7, "share"),
        (1, np.bool_(True), "seed"),
    ],
)
def test_invalid_options(share, seed, message):
    with pytest.raises(ValueError, match=message):
        construct_tax_units(
            _base(), 2024, surviving_spouse_share=share, surviving_spouse_seed=seed
        )


@pytest.mark.parametrize("share,seed", [(1, None), (None, 7), (1, 7)])
def test_census_rejects_options(share, seed):
    with pytest.raises(ValueError, match="policyengine"):
        construct_tax_units(
            _base(),
            2024,
            mode="census_documented",
            surviving_spouse_share=share,
            surviving_spouse_seed=seed,
        )


@pytest.mark.parametrize("death", [2023, 2023.5])
def test_census_ignores_year(death):
    expected = construct_tax_units(_base(), 2024, mode="census_documented")
    actual = construct_tax_units(
        _base().assign(SPOUSE_DEATH_YEAR=[death, 0]), 2024, mode="census_documented"
    )
    for left, right in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(left, right)


def test_assignments_unchanged():
    people = _base()
    baseline, _ = construct_tax_units(people, 2024)
    known, _ = construct_tax_units(people.assign(SPOUSE_DEATH_YEAR=[2023, 0]), 2024)
    drawn, _ = construct_tax_units(
        people, 2024, surviving_spouse_share=1, surviving_spouse_seed=7
    )
    for assignments in (known, drawn):
        pd.testing.assert_frame_equal(baseline, assignments)
