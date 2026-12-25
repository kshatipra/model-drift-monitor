import numpy as np
import pytest

import simulate
from drift import check, psi, verdict


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_same_data_gives_zero(rng):
    data = rng.normal(size=1000)
    assert psi(data, data) == pytest.approx(0)


def test_known_value():
    # Two bins, 50/50 before and 80/20 now: (0.8-0.5)*ln(0.8/0.5) + (0.2-0.5)*ln(0.2/0.5) = 0.416
    old = np.array([0] * 50000 + [1] * 50000)
    new = np.array([0] * 80000 + [1] * 20000)
    assert psi(old + 0.0, new + 0.0, bins=2) == pytest.approx(0.416, abs=0.001)


def test_bigger_shift_gives_bigger_value(rng):
    old = rng.normal(size=5000)
    small, big = psi(old, rng.normal(0.3, size=5000)), psi(old, rng.normal(1.0, size=5000))
    assert 0 < small < big


def test_values_outside_the_old_range_are_no_problem():
    assert np.isfinite(psi(np.arange(100.0), np.full(50, 1e9)))


@pytest.mark.parametrize("new", [[], [1.0, np.nan], [np.inf]])
def test_refuses_unusable_data(new):
    with pytest.raises(ValueError):
        psi(np.arange(10.0), np.array(new))


def test_names_the_column_that_changed(rng):
    old, new = rng.normal(size=(500, 3)), rng.normal(size=(500, 3))
    new[:, 1] += 1
    assert next(iter(check(old, new, ["a", "b", "c"]))) == "b"


def test_verdict_uses_the_biggest_value():
    assert [verdict({"a": 0.01, "b": value}) for value in (0.05, 0.15, 0.4)] == ["ok", "warning", "ALARM"]


def test_alarm_starts_in_the_right_week():
    for seed in range(5):
        alarms = [row["week"] for row in simulate.run(seed) if row["verdict"] == "ALARM"]
        assert alarms == [6, 7, 8, 9, 10]
