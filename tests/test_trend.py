from datetime import date

import numpy as np
import pytest
from scipy import stats

from calsb.trend import (
    HistoryPoint,
    decimal_year,
    fit_band,
    in_band,
    load_series,
    prediction_interval,
)


def test_decimal_year_uses_start_of_year_as_zero() -> None:
    """Catch date conversion changes that shift every fitted trend."""
    assert decimal_year(date(2024, 1, 1)) == 2024.0


def test_exact_line_has_zero_width_prediction_interval() -> None:
    """Catch regressions that add interval width to a perfect linear fit."""
    point, lower, upper = prediction_interval([0, 1, 2, 3], [0, 2, 4, 6], 4)

    assert point == 8.0
    assert lower == upper == 8.0


def test_noisy_interval_matches_independent_prediction_formula() -> None:
    """Catch intervals that use the wrong residual variance or prediction multiplier."""
    xs = np.array([0.0, 1.0, 2.0, 3.0])
    ys = np.array([1.0, 2.0, 2.0, 4.0])
    x0 = 4.0
    slope, intercept = np.polyfit(xs, ys, 1)
    residuals = ys - (intercept + slope * xs)
    residual_variance = np.sum(residuals**2) / (len(xs) - 2)
    x_mean = np.mean(xs)
    x_ss = np.sum((xs - x_mean) ** 2)
    expected_half_width = stats.t.ppf(0.975, len(xs) - 2) * np.sqrt(
        residual_variance * (1 + 1 / len(xs) + (x0 - x_mean) ** 2 / x_ss)
    )

    point, lower, upper = prediction_interval(xs, ys, x0)

    assert point == pytest.approx(4.5)
    assert (upper - lower) / 2 == pytest.approx(expected_half_width)
    assert expected_half_width == pytest.approx(4.02, abs=0.01)


def test_prediction_interval_requires_three_observations() -> None:
    """Catch invalid t intervals being returned with fewer than three points."""
    with pytest.raises(ValueError, match="three observations"):
        prediction_interval([0, 1], [1, 2], 2)


def test_in_band_includes_both_endpoints() -> None:
    """Catch boundary scores being classified outside the prediction band."""
    assert in_band(10, 10, 20)
    assert in_band(20, 10, 20)
    assert not in_band(9.99, 10, 20)


def test_load_series_filters_and_converts_accuracy_to_percent(tmp_path) -> None:
    """Catch CSV fractions being treated as percentages or left in file order."""
    csv_path = tmp_path / "series.csv"
    csv_path.write_text(
        "model,release_date,accuracy\nSecond,2024-02-01,0.55\nFirst,2024-01-01,0.4\n",
        encoding="utf-8",
    )

    history = load_series(csv_path, ["Second", "First"])

    assert [point.model for point in history] == ["First", "Second"]
    assert [point.release_date for point in history] == [date(2024, 1, 1), date(2024, 2, 1)]
    assert [point.accuracy for point in history] == pytest.approx([40.0, 55.0])


def test_fit_band_uses_release_dates_and_percentage_accuracy() -> None:
    """Catch fitting against row order or fractional rather than percentage scores."""
    history = [
        HistoryPoint("A", date(2020, 1, 1), 10),
        HistoryPoint("B", date(2021, 1, 1), 20),
        HistoryPoint("C", date(2022, 1, 1), 30),
    ]

    assert fit_band(history, date(2023, 1, 1)) == (40.0, 40.0, 40.0)
