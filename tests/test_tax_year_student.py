import numpy as np
import pandas as pd
import pytest

from microunit import CENSUS_DOCUMENTED_MODE, construct_tax_units

FLAG = "FULL_TIME_STUDENT_IN_TAX_YEAR"


def _family(age=21, *, enrolled=True, wages=12_000):
    return pd.DataFrame(
        {
            "PH_SEQ": 1,
            "A_LINENO": [1, 2],
            "A_AGE": [45, age],
            "A_MARITL": 7,
            "A_SPOUSE": 0,
            "PEPAR1": [0, 1],
            "PEPAR2": 0,
            "A_EXPRRP": [1, 5],
            "WSAL_VAL": [45_000, wages],
            "A_ENRLW": [0, int(enrolled)],
            "A_FTPT": [0, 2 if enrolled else 0],
            "A_HSCOL": [0, 2 if enrolled else 0],
        }
    )


@pytest.mark.parametrize("answer", ["absent", 0, 1, None])
@pytest.mark.parametrize("case", ["21", "23", "24", "married", "difficulty", "parents"])
def test_student_age_test(case, answer):
    age = int(case) if case.isdigit() else 21
    people = _family(age, enrolled=answer != 1)
    if case == "difficulty":
        people["PEDISPHY"] = [0, 1]
    if case in ("married", "parents"):
        people.loc[2] = people.loc[0]
        people.loc[2, ["A_LINENO", "A_EXPRRP", "WSAL_VAL"]] = [3, 12, 60_000]
        if case == "married":
            people.loc[1:, "A_MARITL"] = 1
            people.loc[1:, "A_SPOUSE"] = [3, 2]
        else:
            people.loc[1, "PEPAR2"] = 3
    if answer != "absent":
        people[FLAG] = None
        people.loc[1, FLAG] = answer
    original = people.copy()
    assignments, _ = construct_tax_units(people, year=2024)
    pd.testing.assert_frame_equal(people, original)
    units = assignments["TAX_ID"].tolist()
    if case == "married":
        assert units[0] != units[1] == units[2]
    elif age == 24 or (answer == 0 and case != "difficulty"):
        assert len(set(units)) == len(people)
    elif case == "parents":
        assert units[0] != units[1] == units[2]
    else:
        assert units[0] == units[1]


@pytest.mark.parametrize(("age", "wages"), [(18, 12_000), (22, 0)])
def test_nonstudent_can_still_qualify(age, wages):
    people = _family(age, wages=wages)
    people[FLAG] = False
    assignments, _ = construct_tax_units(people, year=2024)
    assert assignments["tax_unit_role_input"].iloc[1] == b"DEPENDENT"


@pytest.mark.parametrize(
    "answers",
    [
        [False, True],
        [0.0, 1.0],
        ["0", " 1 "],
        [b"0", b"1"],
        pd.array([pd.NA, True], dtype="boolean"),
        pd.array([pd.NA, 1], dtype="Int64"),
    ],
)
def test_annual_answer_without_survey_columns(answers):
    people = _family().drop(columns=["A_ENRLW", "A_FTPT", "A_HSCOL"])
    people[FLAG] = answers
    assignments, _ = construct_tax_units(people, year=2024)
    assert assignments["TAX_ID"].nunique() == 1


@pytest.mark.parametrize("blank", [None, np.nan, pd.NA, " "])
def test_blank_falls_back_per_person(blank):
    people = _family()
    people[FLAG] = [0, blank]
    assignments, _ = construct_tax_units(people, year=2024)
    assert assignments["TAX_ID"].nunique() == 1


@pytest.mark.parametrize("invalid", [2, -1, 0.5, "yes", np.inf, -np.inf])
def test_invalid_answer(invalid):
    people = _family()
    people[FLAG] = [invalid, None]
    with pytest.raises(ValueError, match=FLAG) as exc:
        construct_tax_units(people, year=2024)
    assert str(invalid) not in str(exc.value)


def test_duplicate_answer():
    people = _family()
    people[FLAG] = 0
    people = pd.concat([people, people[[FLAG]]], axis=1)
    with pytest.raises(ValueError, match=FLAG):
        construct_tax_units(people, year=2024)
    construct_tax_units(people, year=2024, mode=CENSUS_DOCUMENTED_MODE)


@pytest.mark.parametrize("answer", [0, 1, None, "invalid"])
def test_census_ignores_answer(answer):
    people = _family(enrolled=answer != 1)
    expected = construct_tax_units(people, year=2024, mode=CENSUS_DOCUMENTED_MODE)
    people[FLAG] = answer
    actual = construct_tax_units(people, year=2024, mode=CENSUS_DOCUMENTED_MODE)
    for result, baseline in zip(actual, expected, strict=True):
        pd.testing.assert_frame_equal(result, baseline)


@pytest.mark.parametrize("enrolled", [True, False])
def test_census_keeps_survey_student_status(enrolled):
    from microunit.tax_unit_construction import _prepare_household_people

    # Census assigns adults to base units before testing dependent age.
    people = _family(enrolled=enrolled)
    people[FLAG] = not enrolled
    _, child = _prepare_household_people(people, 1, CENSUS_DOCUMENTED_MODE)
    assert child.is_full_time_student is enrolled
